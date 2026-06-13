import torch
import os
import shutil
import random
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Dataset Sınıfları
from dataset_v2 import UnifiedDetectionDataset
from dataset_json import CorrectedJSONDataset

# --- RTX & DONANIM OPTİMİZASYONLARI ---
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

# --- AYARLAR ---
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
NUM_CLASSES = 4
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.00001  # Çok düşük (Fine-Tuning)

# --- KLASÖR YOLLARI (Kendi yollarınla güncelle!) ---
OLD_HARDHAT_TRAIN = r"C:\Users\keles\Downloads\archive (4)\train\train"
OLD_TRAFFIC_DATA = r"C:\Users\keles\PycharmProjects\PythonProject1\dataset\traffic_sign_dataset"

# Proje Yolları (Otomatik)
BASE_PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_FIXED_DIR = os.path.join(BASE_PROJ_DIR, "dataset_v2", "fixed")
NEW_ARCHIVE_DIR = os.path.join(BASE_PROJ_DIR, "dataset_v2", "archive")

# Model Yolları
BASE_MODEL_PATH = os.path.join(BASE_PROJ_DIR, "models", "base_model.pth")
ACTIVE_MODEL_PATH = os.path.join(BASE_PROJ_DIR, "models", "active_model.pth")  # Çıktı


def get_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.3))


def collate_fn(batch):
    return tuple(zip(*batch))


def main():
    print(f"Active Learning Başlatılıyor... Cihaz: {DEVICE}")

    # 1. YENİ VERİLERİ KONTROL ET
    if not os.path.exists(NEW_FIXED_DIR) or len(os.listdir(NEW_FIXED_DIR)) == 0:
        print("  HATA: 'dataset_v2/fixed' klasörü boş! Eğitilecek yeni veri yok.")
        return False

    transforms = get_transforms()
    datasets_to_concat = []

    # --- A. YENİ VERİLER (HEPSİ) ---
    print("[INFO] Yeni (Fixed) veriler yükleniyor...")
    ds_new = CorrectedJSONDataset(NEW_FIXED_DIR, transforms=transforms)
    datasets_to_concat.append(ds_new)
    print(f"   -> {len(ds_new)} adet yeni örnek.")

    # --- B. REPLAY BUFFER ---
    # Unutmayı önlemek için eski setten rastgele 100 örnek alıyoruz
    BUFFER_SIZE = 100
    print(f"[INFO] Replay Buffer hazırlanıyor (Rastgele {BUFFER_SIZE} eski örnek)...")

    try:
        # Arşiv ve Orijinal veriyi bir havuz yap
        ds_old_full = UnifiedDetectionDataset(
            hardhat_root=OLD_HARDHAT_TRAIN,
            traffic_root=OLD_TRAFFIC_DATA,
            transforms=transforms,
            cache_in_ram=False  # Hız için cache kapalı
        )

        total_old = len(ds_old_full)
        indices = random.sample(range(total_old), min(BUFFER_SIZE, total_old))
        ds_buffer = Subset(ds_old_full, indices)
        datasets_to_concat.append(ds_buffer)
        print(f"   -> {len(ds_buffer)} adet eski örnek havuza eklendi.")

    except Exception as e:
        print(f"  UYARI: Eski veri seti yüklenemedi: {e}")
        print("Sadece yeni verilerle devam edilecek (Riskli!)")

    # --- C. BİRLEŞTİRME ---
    final_dataset = ConcatDataset(datasets_to_concat)
    print(f"--- TOPLAM EĞİTİM KÜMESİ: {len(final_dataset)} ---")

    data_loader = DataLoader(
        final_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True
    )

    # --- MODEL YÜKLEME ---
    print(f"[INFO] Model yükleniyor: {BASE_MODEL_PATH}")
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    # Eğer daha önce active learning yapıldıysa en son modeli, yoksa base modeli yükle
    load_path = ACTIVE_MODEL_PATH if os.path.exists(ACTIVE_MODEL_PATH) else BASE_MODEL_PATH

    checkpoint = torch.load(load_path, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)

    # --- DONDURMA (FREEZING BACKBONE) ---
    # Sadece kafa kısmını eğiteceğiz, gövdeyi dondur.
    print("[INFO] Backbone donduruluyor (Hızlandırma)...")
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Sadece eğitilebilir parametreleri optimizer'a ver
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0005)

    # --- EĞİTİM DÖNGÜSÜ ---
    model.train()
    print("\n>>> Hızlı Eğitim Başlıyor...")

    for epoch in range(EPOCHS):
        epoch_loss = 0
        batch_cnt = 0
        for images, targets in data_loader:
            images = [img.to(DEVICE) for img in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            batch_cnt += 1

        avg_loss = epoch_loss / batch_cnt
        print(f"   Epoch {epoch + 1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # --- KAYDETME ---
    torch.save(model.state_dict(), ACTIVE_MODEL_PATH)
    print(f" Yeni model kaydedildi: {ACTIVE_MODEL_PATH}")

    # --- VERİ GÖÇÜ ---
    print("[INFO] İşlenen veriler Arşiv'e taşınıyor...")
    if not os.path.exists(NEW_ARCHIVE_DIR): os.makedirs(NEW_ARCHIVE_DIR)

    moved_count = 0
    for filename in os.listdir(NEW_FIXED_DIR):
        src = os.path.join(NEW_FIXED_DIR, filename)
        dst = os.path.join(NEW_ARCHIVE_DIR, filename)
        shutil.move(src, dst)
        moved_count += 1

    print(f"  {moved_count} dosya 'dataset_v2/archive' klasörüne taşındı.")
    return True


if __name__ == "__main__":
    success = main()