import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import box_iou, nms
from tqdm import tqdm
from dataset_v2 import UnifiedDetectionDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# --- AYARLAR ---
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
MODEL_PATH = r"C:\Users\keles\PycharmProjects\PythonProject1\src\checkpoints_final\best_model.pth"

# Validasyon Veri Yolları
HARDHAT_VALID = r"C:\Users\keles\Downloads\archive (4)\valid\valid"
TRAFFIC_VALID = r"C:\Users\keles\PycharmProjects\PythonProject1\dataset\traffic_sign_dataset\valid"

OUTPUT_DIR = "inference_results"
CONFIDENCE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.50

# Sınıflar: 0: Background, 1: Hardhat, 2: No-Hardhat, 3: Traffic
# Confusion Matrix için Background'ı sona atacağız (görselleştirme sırasında)
NUM_CLASSES = 4
CLASS_MAP = {1: "Hardhat", 2: "No-Hardhat", 3: "Traffic"}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_transforms():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def load_model():
    print(f"[INFO] Model yükleniyor: {MODEL_PATH}")
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def match_boxes(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, iou_thresh):
    """
    Confusion Matrix için Gerçek ve Tahmin kutularını eşleştirir.
    """
    matched_gt = set()
    y_true = []
    y_pred = []

    # Tahminleri skora göre sırala (En yüksekten düşüğe)
    if len(pred_scores) > 0:
        sorted_indices = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[sorted_indices]
        pred_labels = pred_labels[sorted_indices]

    # --- Eşleşenleri ve Yanlış Sınıfları Bul ---
    if len(gt_boxes) > 0 and len(pred_boxes) > 0:
        iou_matrix = box_iou(gt_boxes, pred_boxes)

        # Her bir tahmin için en iyi GT'yi bul
        for pred_idx in range(len(pred_boxes)):
            if len(gt_boxes) == 0: break  # GT kalmadıysa çık

            # Bu tahminin tüm GT'lerle IoU'su
            ious = iou_matrix[:, pred_idx]
            max_iou, max_gt_idx = torch.max(ious, dim=0)

            gt_idx = max_gt_idx.item()

            if max_iou >= iou_thresh:
                # Eşleşme var
                if gt_idx not in matched_gt:
                    # Daha önce eşleşmemiş bir GT ise
                    matched_gt.add(gt_idx)
                    y_true.append(gt_labels[gt_idx].item())  # Gerçek sınıf
                    y_pred.append(pred_labels[pred_idx].item())  # Tahmin edilen sınıf
                else:
                    # Bu GT zaten başka bir tahminle eşleşmiş.
                    # O zaman bu tahmin "Fazladan"dır (Duplicate) -> Background (0) sandı ama biz bişey dedik
                    y_true.append(0)
                    y_pred.append(pred_labels[pred_idx].item())
            else:
                # IoU düşük -> Model boşluğa kutu çizmiş (Background -> Class)
                y_true.append(0)
                y_pred.append(pred_labels[pred_idx].item())

    # --- Hiç bulunamayan GT'ler (Missed / FN) ---
    for i in range(len(gt_boxes)):
        if i not in matched_gt:
            y_true.append(gt_labels[i].item())  # Gerçekte var
            y_pred.append(0)  # Ama model bulamadı (Background dedi)

    # --- Sadece Tahmin Var, GT Yoksa (Tüm tahminler FP) ---
    if len(gt_boxes) == 0 and len(pred_boxes) > 0:
        for i in range(len(pred_boxes)):
            y_true.append(0)
            y_pred.append(pred_labels[i].item())

    return y_true, y_pred


def plot_confusion_matrix(y_true, y_pred, save_path):
    """
    Confusion Matrix çizer ve kaydeder.
    """
    # Etiket Listesi: 0: Background, 1: Hardhat, 2: No-H, 3: Traffic
    labels = [0, 1, 2, 3]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # İstediğimiz sıra: [Hardhat, No, Traffic, Background]

    # Yeniden sıralama
    new_order = [1, 2, 3, 0]
    cm = cm[new_order, :][:, new_order]

    display_labels = ["Hardhat", "No-Hardhat", "Traffic", "Background"]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=display_labels, yticklabels=display_labels)
    plt.xlabel('Tahmin Edilen (Predicted)')
    plt.ylabel('Gerçek (Actual)')
    plt.title('Confusion Matrix (Object Detection)')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[INFO] Confusion Matrix kaydedildi: {save_path}")
    plt.close()


def calculate_metrics_and_matrix(model, dataloader):
    # Metrik sayaçları
    class_stats = {k: {'TP': 0, 'FP': 0, 'FN': 0} for k in CLASS_MAP.keys()}

    # Matrix için listeler
    all_y_true = []
    all_y_pred = []

    print(f"[INFO] {len(dataloader.dataset)} görsel analiz ediliyor...")

    with torch.no_grad():
        for i, (images, targets) in enumerate(tqdm(dataloader)):
            images = [img.to(DEVICE) for img in images]
            outputs = model(images)

            # Görselleştirme (İlk 10)
            if i < 20:
                save_visual_result(images[0], targets[0], outputs[0], i)

            for output, target in zip(outputs, targets):
                gt_boxes = target['boxes'].to(DEVICE)
                gt_labels = target['labels'].to(DEVICE)

                # Tahminleri filtrele
                keep = output['scores'] > CONFIDENCE_THRESHOLD
                pred_boxes = output['boxes'][keep]
                pred_labels = output['labels'][keep]
                pred_scores = output['scores'][keep]

                # --- Confusion Matrix Verisi Topla ---
                y_t, y_p = match_boxes(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, IOU_THRESHOLD)
                all_y_true.extend(y_t)
                all_y_pred.extend(y_p)

                # --- Klasik Metrik Hesabı (TP/FP/FN) ---
                for cls_id in CLASS_MAP.keys():
                    cls_gt_boxes = gt_boxes[gt_labels == cls_id]
                    cls_pred_boxes = pred_boxes[pred_labels == cls_id]
                    cls_pred_scores = pred_scores[pred_labels == cls_id]

                    if len(cls_pred_boxes) == 0:
                        class_stats[cls_id]['FN'] += len(cls_gt_boxes)
                        continue

                    if len(cls_gt_boxes) == 0:
                        class_stats[cls_id]['FP'] += len(cls_pred_boxes)
                        continue

                    iou_matrix = box_iou(cls_pred_boxes, cls_gt_boxes)
                    matched_gt = set()
                    sorted_indices = torch.argsort(cls_pred_scores, descending=True)

                    for pred_idx in sorted_indices:
                        max_iou, gt_idx = torch.max(iou_matrix[pred_idx], dim=0)
                        if max_iou >= IOU_THRESHOLD and gt_idx.item() not in matched_gt:
                            class_stats[cls_id]['TP'] += 1
                            matched_gt.add(gt_idx.item())
                        else:
                            class_stats[cls_id]['FP'] += 1

                    class_stats[cls_id]['FN'] += len(cls_gt_boxes) - len(matched_gt)

    return class_stats, all_y_true, all_y_pred


def save_visual_result(image_tensor, target, output, idx):
    img = image_tensor.cpu().permute(1, 2, 0).numpy()
    img = (img * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for box, label in zip(target['boxes'], target['labels']):
        x1, y1, x2, y2 = box.int().cpu().numpy()
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"GT: {CLASS_MAP.get(label.item(), '?')}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # NMS Uygula (Görsel Temizlik İçin)
    keep = output['scores'] > CONFIDENCE_THRESHOLD
    boxes = output['boxes'][keep]
    scores = output['scores'][keep]
    labels = output['labels'][keep]

    # Görselleştirirken NMS yapalım ki temiz görünsün
    nms_idx = nms(boxes, scores, 0.3)
    boxes = boxes[nms_idx]
    labels = labels[nms_idx]
    scores = scores[nms_idx]

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.int().cpu().numpy()
        lbl = label.item()
        color = (255, 0, 0)
        if lbl == 2:
            color = (0, 0, 255)
        elif lbl == 3:
            color = (0, 165, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{CLASS_MAP.get(lbl, '?')} {score:.2f}", (x1, y2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_{idx}.jpg"), img)


def print_report(stats):
    print("\n" + "=" * 60)
    print(f"{'SINIF':<15} | {'PRECISION':<10} | {'RECALL':<10} | {'F1 SCORE':<10} | {'TP/FP/FN'}")
    print("=" * 60)

    total_tp, total_fp, total_fn = 0, 0, 0

    for cls_id, counts in stats.items():
        tp = counts['TP']
        fp = counts['FP']
        fn = counts['FN']

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        cls_name = CLASS_MAP.get(cls_id, "Unknown")
        print(f"{cls_name:<15} | {precision:.4f}     | {recall:.4f}     | {f1:.4f}     | {tp}/{fp}/{fn}")

        total_tp += tp
        total_fp += fp
        total_fn += fn

    print("-" * 60)
    g_prec = total_tp / (total_tp + total_fp + 1e-6)
    g_rec = total_tp / (total_tp + total_fn + 1e-6)
    g_f1 = 2 * (g_prec * g_rec) / (g_prec + g_rec + 1e-6)
    print(
        f"{'GENEL (Micro)':<15} | {g_prec:.4f}     | {g_rec:.4f}     | {g_f1:.4f}     | {total_tp}/{total_fp}/{total_fn}")
    print("=" * 60)


def collate_fn(batch):
    return tuple(zip(*batch))


if __name__ == "__main__":
    test_ds = UnifiedDetectionDataset(
        HARDHAT_VALID,
        TRAFFIC_VALID,
        transforms=get_transforms(),
        cache_in_ram=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    model = load_model()

    # Metrikleri ve Matrix verilerini hesapla
    stats, y_true, y_pred = calculate_metrics_and_matrix(model, test_loader)

    # Raporu Yazdır
    print_report(stats)

    # Matrixi Çiz ve Kaydet
    plot_confusion_matrix(y_true, y_pred, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))