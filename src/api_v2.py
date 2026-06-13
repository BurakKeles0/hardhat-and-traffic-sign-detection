import gc
import os
import base64
from contextlib import asynccontextmanager
import cv2
import numpy as np
import torch
import torchvision
from fastapi import FastAPI, File, UploadFile
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import nms
from torchvision.transforms import functional as F

# --- XAI Imports ---
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.model_targets import FasterRCNNBoxScoreTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==========================================================================================
#   AYARLAR
# ==========================================================================================

CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(CURRENT_FILE)  # src klasörü
PROJECT_ROOT = os.path.dirname(SRC_DIR)  # Proje ana dizini

# Modeller 'models' klasöründe aranacak
BASE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "base_model.pth")
ACTIVE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "active_model.pth")

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# 0:Bg, 1:Hardhat, 2:No-Hardhat, 3:Traffic
NUM_CLASSES_TRAINED = 4

CLASS_NAMES = {
    1: "Hardhat",
    2: "No-Hardhat",
    3: "Traffic"
}

# Global Değişken
model = None


# ==========================================================================================
# MODEL YÖNETİMİ
# ==========================================================================================
def get_model_instance(num_classes):
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return m


def load_best_available_model():
    """
    Varsa 'active_model.pth' (yeni eğitilmiş), yoksa 'base_model.pth' yükler.
    """
    global model

    if model is not None:
        print("[SİSTEM] Eski model hafızadan siliniyor...")
        del model
        model = None
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

    # Hangi modelin yükleneceğine karar ver
    if os.path.exists(ACTIVE_MODEL_PATH):
        load_path = ACTIVE_MODEL_PATH
        model_type = "  ACTIVE"
    elif os.path.exists(BASE_MODEL_PATH):
        load_path = BASE_MODEL_PATH
        model_type = "  BASE"
    else:
        raise FileNotFoundError("Hiçbir model dosyası (base veya active) bulunamadı!")

    print(f"[SİSTEM] Yüklenen Model: {model_type}")
    print(f"         Yol: {load_path}")

    # Modeli oluştur ve ağırlıkları yükle
    temp_model = get_model_instance(NUM_CLASSES_TRAINED)
    checkpoint = torch.load(load_path, map_location=DEVICE)

    if 'model_state_dict' in checkpoint:
        temp_model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        temp_model.load_state_dict(checkpoint['model'])
    else:
        temp_model.load_state_dict(checkpoint)

    temp_model.to(DEVICE)
    temp_model.eval()

    # Global modeli güncelle
    model = temp_model



# ==========================================================================================
# TAHMİN FONKSİYONLARI
# ==========================================================================================
def get_predictions(frame, model_instance, device, threshold):
    # Model None ise işlem yapma
    if model_instance is None:
        return []

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_tensor = F.to_tensor(image).to(device)

    model_instance.eval()
    with torch.no_grad():
        predictions = model_instance([image_tensor])

    output = predictions[0]

    # Tensörleri al
    boxes = output['boxes']
    scores = output['scores']
    labels = output['labels']

    # 1. EŞİK FİLTRESİ (Düşük skorluları baştan ele)
    # Bu işlem NMS'e girecek yükü azaltır
    keep_score = scores > threshold
    boxes = boxes[keep_score]
    scores = scores[keep_score]
    labels = labels[keep_score]

    # 2. NMS UYGULAMA (Çakışma Önleme)
    # iou_threshold=0.3 demek: Kutular %30'dan fazla örtüşürse birini sil.
    # Bu değeri düşürürsen (0.2) daha agresif siler, artırırsan (0.5) daha çok kutu bırakır.
    keep_indices = nms(boxes, scores, iou_threshold=0.3)

    final_boxes = boxes[keep_indices]
    final_scores = scores[keep_indices]
    final_labels = labels[keep_indices]

    # 3. SONUÇLARI HAZIRLA (CPU ve Numpy dönüşümü)
    results = []
    final_boxes_np = final_boxes.cpu().numpy()
    final_scores_np = final_scores.cpu().numpy()
    final_labels_np = final_labels.cpu().numpy()

    for i in range(len(final_boxes_np)):
        score = float(final_scores_np[i])
        # Zaten yukarıda filtreledik ama garanti olsun
        if score < threshold:
            continue

        label_id = int(final_labels_np[i])
        class_name = CLASS_NAMES.get(label_id, "Unknown")

        results.append({
            "box": final_boxes_np[i].astype(int).tolist(),
            "label": class_name,
            "score": score
        })
    return results


def generate_heatmap(model_instance, frame, device, threshold):

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_float = np.float32(img_rgb) / 255.0
    h, w = img_rgb.shape[:2]
    input_tensor = F.to_tensor(img_rgb).to(device).unsqueeze(0)

    model_instance.eval()
    with torch.no_grad():
        preds = model_instance([input_tensor.squeeze(0)])[0]

    boxes = preds["boxes"]
    scores = preds["scores"]
    valid_idx = scores > threshold
    boxes = boxes[valid_idx]
    labels = preds["labels"][valid_idx]

    if len(boxes) == 0: return None

    MAX_BOXES = 10
    if len(boxes) > MAX_BOXES:
        boxes = boxes[:MAX_BOXES]
        labels = labels[:MAX_BOXES]

    combined_cam = np.zeros((h, w), dtype=np.float32)

    for i, box in enumerate(boxes):
        try:
            model_instance.zero_grad()
            cam = EigenCAM(model=model_instance, target_layers=[model_instance.backbone.body.layer4[-1]])
            target = [FasterRCNNBoxScoreTarget(labels=labels[i].unsqueeze(0), bounding_boxes=box.unsqueeze(0))]
            grayscale_cam = cam(input_tensor=input_tensor, targets=target)[0]

            x1, y1, x2, y2 = box.int().cpu().numpy()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask = np.zeros_like(grayscale_cam);
            mask[y1:y2, x1:x2] = 1.0
            combined_cam = np.maximum(combined_cam, grayscale_cam * mask)

            del cam, grayscale_cam, mask, target
            gc.collect()
            if device.type == 'cuda': torch.cuda.empty_cache()
        except:
            continue

    if combined_cam.max() == 0: return None
    combined_cam /= combined_cam.max()
    return show_cam_on_image(img_float, combined_cam, use_rgb=True)


# ==========================================================================================
# LIFESPAN & APP
# ==========================================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("  Sistem Başlatılıyor...")
    try:
        load_best_available_model()
        print(" API ve Model Hazır!")
    except Exception as e:
        print(f" Başlangıç Hatası: {e}")
    yield
    print("Sistem Kapatılıyor...")
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()


app = FastAPI(title="Hardhat/Traffic Active Learning API", lifespan=lifespan)


# ==========================================================================================
# ENDPOINTLER
# ==========================================================================================
@app.get("/")
def home():
    return {"status": "running", "classes": CLASS_NAMES}


@app.post("/reload_model")
def reload_api_model():
    """
    Eğitim bittikten sonra frontend bu endpoint'i çağırır.
    API, sunucuyu kapatmadan yeni modeli RAM'e yükler.
    """
    try:
        model_status = load_best_available_model()
        return {"status": "success", "loaded_model": model_status}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = 0.60):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None: return {"error": "Görüntü bozuk."}
    return get_predictions(img, model, DEVICE, threshold)


@app.post("/explain")
async def explain(file: UploadFile = File(...), threshold: float = 0.20):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None: return {"error": "Görüntü bozuk."}
    try:
        heatmap = generate_heatmap(model, img, DEVICE, threshold)
        if heatmap is None: return {"message": "Heatmap yok."}
        _, buffer = cv2.imencode('.jpg', heatmap)
        return {"heatmap_base64": base64.b64encode(buffer).decode('utf-8')}
    except Exception as e:
        return {"error": str(e)}