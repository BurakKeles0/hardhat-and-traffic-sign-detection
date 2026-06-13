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
from torchvision.transforms import functional as F

# --- XAI Imports ---
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.model_targets import FasterRCNNBoxScoreTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==========================================================================================
# ⚙️ AYARLAR
# ==========================================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hardhat_final.pth")

CONFIDENCE_THRESHOLD = 0.80
HEATMAP_THRESHOLD = 0.10

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

CLASS_NAMES = {1: "Hardhat", 2: "No-Hardhat"}

# Global Değişkenler
model = None


# ==========================================================================================
# MODEL VE YARDIMCI FONKSİYONLAR
# ==========================================================================================
def get_model(num_classes):
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return m


def get_predictions(frame, model_instance, device, threshold):
    """
    Standart tahmin fonksiyonu (Inference).
    """
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_tensor = F.to_tensor(image).to(device)

    model_instance.eval()
    with torch.no_grad():
        predictions = model_instance([image_tensor])

    output = predictions[0]
    boxes = output['boxes'].cpu().float().numpy()
    scores = output['scores'].cpu().float().numpy()
    labels = output['labels'].cpu().numpy()

    results = []
    for i in range(len(boxes)):
        score = float(scores[i])
        if score < threshold:
            continue

        label_id = int(labels[i])
        class_name = CLASS_NAMES.get(label_id, "Unknown")
        if class_name == "Unknown":
            continue

        results.append({
            "box": boxes[i].astype(int).tolist(),
            "label": class_name,
            "score": score
        })
    return results


def generate_heatmap(model_instance, frame, device, threshold):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_float = np.float32(img_rgb) / 255.0
    h, w = img_rgb.shape[:2]

    # Model girişi (1, C, H, W)
    input_tensor = F.to_tensor(img_rgb).to(device).unsqueeze(0)

    model_instance.eval()

    # ADIM 1: Sadece kutuları bul (Gradyan yok, hızlı ve hafif)
    with torch.no_grad():
        preds = model_instance([input_tensor.squeeze(0)])[0]

    boxes = preds["boxes"]
    scores = preds["scores"]

    valid_idx = scores > threshold
    boxes = boxes[valid_idx]
    scores = scores[valid_idx]
    labels = preds["labels"][valid_idx]

    if len(boxes) == 0:
        return None

    # Güvenlik Limiti (Max 3 kutu)
    MAX_BOXES = 7
    if len(boxes) > MAX_BOXES:
        # En yüksek skorlu 3 tanesini al
        # Not: Faster R-CNN çıktıları genelde zaten sıralıdır ama garantiye alalım
        top_indices = torch.topk(scores, k=MAX_BOXES).indices
        boxes = boxes[top_indices]
        # scores = scores[top_indices] # İleride loglamak istersen lazım olur

    combined_cam = np.zeros((h, w), dtype=np.float32)

    print("DEBUG | boxes shape:", boxes.shape)
    print("DEBUG | scores:", scores.detach().cpu().numpy())


    for i, box in enumerate(boxes):
        try:
            # ADIM 3: Gradyan Temizliği (Akademik Hijyen)
            # Önceki işlemlerden kalan gradyanları sıfırla
            model_instance.zero_grad()

            # Her kutu için taze GradCAM (State güvenliği için)
            cam = EigenCAM(
                model=model_instance,
                target_layers=[model_instance.backbone.body.layer4[-1]]
            )

            # Labels=None ile sadece "Objectness" (Nesne varlığına) odaklan
            target = [FasterRCNNBoxScoreTarget(
                labels=labels[i].unsqueeze(0),
                bounding_boxes=box.unsqueeze(0)
            )]

            # Grad-CAM Hesaplama (Burada gradyanlar otomatik açılır)
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=target
            )[0]

            print(
                f"DEBUG | Box {i} CAM min={grayscale_cam.min():.6f} "
                f"max={grayscale_cam.max():.6f} "
                f"mean={grayscale_cam.mean():.6f}"
            )

            # ADIM 4: Maskeleme (Kutu dışını sil)
            x1, y1, x2, y2 = box.int().cpu().numpy()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            mask = np.zeros_like(grayscale_cam)
            mask[y1:y2, x1:x2] = 1.0

            combined_cam = np.maximum(combined_cam, grayscale_cam * mask)

            # ADIM 5: Temizlik (VRAM Koruması)
            del cam, grayscale_cam, mask, target
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"HATA (Box {i}): Heatmap üretilirken hata oluştu: {e}")
            continue

    if combined_cam.max() == 0:
        return None

    combined_cam /= combined_cam.max()
    visualization = show_cam_on_image(img_float, combined_cam, use_rgb=True)

    return visualization


# ==========================================================================================
# FASTAPI YAŞAM DÖNGÜSÜ
# ==========================================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print("⏳ Model ve XAI modülü yükleniyor...")
    try:
        model = get_model(num_classes=3)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(DEVICE)
        model.eval()

        # Isınma turu
        if DEVICE.type == 'cuda':
            dummy = torch.rand(1, 3, 640, 640).to(DEVICE)
            with torch.no_grad():
                model(dummy)

        print("✅ EigenCam modülü hazır!")
        print(f"✅ Model {DEVICE} üzerinde hazır!")

    except Exception as e:
        print(f"❌ Yükleme hatası: {e}")

    yield

    print("Sunucu kapatılıyor...")
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()


app = FastAPI(title="Hardhat Detection & XAI API", lifespan=lifespan)


# ==========================================================================================
# ENDPOINTLER
# ==========================================================================================
@app.get("/")
def home():
    return {"message": "API Hazır. /predict ve /explain endpointleri aktif."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Görüntü okunamadı."}

    predictions = get_predictions(img, model, DEVICE, CONFIDENCE_THRESHOLD)
    return predictions


@app.post("/explain")
async def explain(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Görüntü okunamadı."}

    try:
        # Threshold fonksiyonun içinde kullanılıyor, global ayardan alıyoruz
        heatmap_img = generate_heatmap(model, img, DEVICE, threshold=HEATMAP_THRESHOLD)

        if heatmap_img is None:
            return {
                "message": f"Eşik değeri ({HEATMAP_THRESHOLD}) geçen nesne bulunamadı veya heatmap oluşturulamadı."}

        _, buffer = cv2.imencode('.jpg', heatmap_img)
        img_str = base64.b64encode(buffer).decode('utf-8')

        return {"heatmap_base64": img_str}

    except Exception as e:
        print(f"Heatmap Hatası: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}