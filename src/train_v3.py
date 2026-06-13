import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import box_iou
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset_v2 import UnifiedDetectionDataset
import os
import sys
from tqdm import tqdm

# --- RTX & DONANIM OPTİMİZASYONLARI ---
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True  # RTX kartlar için hızlandırma
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True  # Sabit input boyutunda hız artışı

# --- AYARLAR ---
NUM_CLASSES = 4  # 0:Bg, 1:Hardhat, 2:No-Hardhat, 3:Traffic
BATCH_SIZE = 4
ACCUMULATION_STEPS = 3
EPOCHS = 6
LEARNING_RATE = 0.00001
NUM_WORKERS = 0

# Dosya Yolları
CHECKPOINT_PATH = r"C:\Users\keles\PycharmProjects\PythonProject1\src\checkpoints_final\best_model.pth"
SAVE_DIR = "checkpoints_final"
HARDHAT_TRAIN = r"C:\Users\keles\Downloads\archive (4)\train\train"
HARDHAT_VALID = r"C:\Users\keles\Downloads\archive (4)\valid\valid"
TRAFFIC_TRAIN = r"C:\Users\keles\PycharmProjects\PythonProject1\dataset\traffic_sign_dataset\train"
TRAFFIC_VALID = r"C:\Users\keles\PycharmProjects\PythonProject1\dataset\traffic_sign_dataset\valid"

os.makedirs(SAVE_DIR, exist_ok=True)
sys.stdout.reconfigure(encoding='utf-8')


def collate_fn(batch):
    return tuple(zip(*batch))


def get_transforms(train=True):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.3))
    else:
        return A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def load_surgery_weights(model, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        print(f"  UYARI: Checkpoint bulunamadı: {checkpoint_path}")
        return model

    print(f"Loading weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path)

    # --- DÜZELTME: Anahtar İsmi Kontrolü ---
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']  # Bizim kaydettiğimiz format bu
    else:
        state_dict = checkpoint  # Sadece state_dict kaydedildiyse

    model_dict = model.state_dict()

    # Eşleşen katmanları filtrele
    pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
    skipped = [k for k in state_dict.keys() if k not in pretrained_dict]

    if len(skipped) > 0:
        print(f"Skipped {len(skipped)} layers (Shape mismatch or missing).")
    else:
        print("  Tüm katmanlar başarıyla yüklendi.")

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    return model

def evaluate_model(model, data_loader, device):
    model.eval()
    true_positives = 0
    false_positives = 0
    total_gt = 0

    print("\n>>> Validasyon Başlıyor...", flush=True)
    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Validation", leave=False):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            outputs = model(images)

            for i, output in enumerate(outputs):
                gt_boxes = targets[i]['boxes']
                gt_labels = targets[i]['labels']
                total_gt += len(gt_boxes)

                keep = output['scores'] > 0.05
                pred_boxes = output['boxes'][keep]
                pred_labels = output['labels'][keep]

                if len(pred_boxes) == 0: continue
                if len(gt_boxes) == 0:
                    false_positives += len(pred_boxes)
                    continue

                iou_matrix = box_iou(pred_boxes, gt_boxes)
                matched_gt = set()

                for box_idx in range(len(pred_boxes)):
                    iou_scores = iou_matrix[box_idx]
                    for m in matched_gt: iou_scores[m] = -1.0
                    best_iou, best_gt_idx = torch.max(iou_scores, dim=0)

                    if best_iou > 0.5 and (best_gt_idx.item() not in matched_gt):
                        if pred_labels[box_idx] == gt_labels[best_gt_idx]:
                            true_positives += 1
                            matched_gt.add(best_gt_idx.item())
                        else:
                            false_positives += 1
                    else:
                        false_positives += 1

    recall = true_positives / (total_gt + 1e-6)
    precision = true_positives / (true_positives + false_positives + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    return precision, recall, f1


def main():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    writer = SummaryWriter(log_dir="runs/unified_experiment_final")

    print(f"Device: {device}")
    print(f"Batch: {BATCH_SIZE} (Accum: {ACCUMULATION_STEPS})")

    # --- DATASET OPTİMİZASYONU (Pin Memory) ---
    print("Datasetler hazırlanıyor...")
    train_ds = UnifiedDetectionDataset(HARDHAT_TRAIN, TRAFFIC_TRAIN, transforms=get_transforms(train=True))
    valid_ds = UnifiedDetectionDataset(HARDHAT_VALID, TRAFFIC_VALID, transforms=get_transforms(train=False))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True  # Hızlı veri aktarımı
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False
    )

    model = FasterRCNN(resnet_fpn_backbone('resnet50', weights='DEFAULT'), num_classes=NUM_CLASSES)
    model.to(device)
    model = load_surgery_weights(model, CHECKPOINT_PATH)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0005)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6
    )

    best_f1 = 0
    global_step = 0
    alpha = 0.1  # Smoothing faktörü

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        batch_count = 0

        # ---  MOVING AVERAGE DEĞİŞKENLERİ ---
        mov_loss = 0.0
        mov_cls = 0.0
        mov_box = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        optimizer.zero_grad()

        for i, (images, targets) in enumerate(pbar):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)

            # --- DETAYLI LOSS AYRIŞTIRMA ---
            loss_classifier = loss_dict['loss_classifier'].item()
            loss_box_reg = loss_dict['loss_box_reg'].item()
            loss_total = sum(loss for loss in loss_dict.values())
            loss_reduced = loss_total / ACCUMULATION_STEPS

            # --- 5. NAN CHECK (V1'den geri geldi) ---
            if torch.isnan(loss_reduced):
                print(f"\n  FATAL: Loss NaN oldu! Batch: {i}")
                optimizer.zero_grad()
                continue  # Bu batch'i atla, eğitimi bozma

            loss_reduced.backward()

            if (i + 1) % ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss_reduced.item() * ACCUMULATION_STEPS
            batch_count += 1
            global_step += 1

            # --- LOGGING ---
            if batch_count == 1:
                mov_loss = loss_total.item()
                mov_cls = loss_classifier
                mov_box = loss_box_reg
            else:
                mov_loss = mov_loss * (1 - alpha) + loss_total.item() * alpha
                mov_cls = mov_cls * (1 - alpha) + loss_classifier * alpha
                mov_box = mov_box * (1 - alpha) + loss_box_reg * alpha

            if i % 10 == 0:
                pbar.set_postfix({
                    'loss': f"{mov_loss:.3f}",
                    'cls': f"{mov_cls:.3f}",
                    'box': f"{mov_box:.3f}",
                    'lr': f"{optimizer.param_groups[0]['lr']:.1e}"
                })
                writer.add_scalar('Loss/Train', loss_total.item(), global_step)
                writer.add_scalar('Loss/Classifier', loss_classifier, global_step)  # Ayrı log
                writer.add_scalar('Loss/BoxReg', loss_box_reg, global_step)  # Ayrı log

        avg_loss = epoch_loss / batch_count
        prec, rec, f1 = evaluate_model(model, valid_loader, device)

        print(f"\n  EPOCH {epoch + 1} SONUÇLARI")
        print(f"   Avg Loss : {avg_loss:.4f}")
        print(f"   F1 Score : {f1:.4f} (P: {prec:.3f}, R: {rec:.3f})")

        writer.add_scalar('Metrics/F1', f1, epoch)
        writer.add_scalar('Metrics/Loss', avg_loss, epoch)

        scheduler.step(avg_loss)

        save_name = os.path.join(SAVE_DIR, "last_model.pth")
        torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, save_name)

        if f1 > best_f1:
            best_f1 = f1
            best_name = os.path.join(SAVE_DIR, "base_model.pth")
            torch.save({'epoch': epoch, 'model': model.state_dict()}, best_name)
            print(f"🏆 REKOR! Model kaydedildi: {best_name}")

    writer.close()
    print("Eğitim Tamamlandı.")


if __name__ == "__main__":
    main()