import os
import cv2
import torch
import numpy as np
import pandas as pd
import random
from torch.utils.data import Dataset
import torchvision.transforms.functional as F


class UnifiedDetectionDataset(Dataset):
    """
    Hibrit Dataset:
    - Hardhat (CSV) -> %25 Subsample uygulanır.
    - Traffic Signs (YOLO TXT) -> Hepsi alınır.
    """

    CLASS_MAP = {
        "Hardhat": 1,
        "NO-Hardhat": 2,
        # Traffic Sign: 3
    }

    def __init__(self, hardhat_root, traffic_root, transforms=None, cache_in_ram=True):
        self.transforms = transforms
        self.cache_in_ram = cache_in_ram
        self.samples = []
        self.image_cache = {}

        # -------------------------------------------------------
        #  HARDHAT VERİLERİNİ YÜKLE (CSV) - %25 LIMITLI
        # -------------------------------------------------------
        if hardhat_root and os.path.exists(hardhat_root):
            csv_path = os.path.join(hardhat_root, "_annotations.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                self.hardhat_groups = {k: v for k, v in df.groupby("filename")}

                # --- SUBSAMPLING (1/4 ALMA İŞLEMİ) ---
                all_filenames = list(self.hardhat_groups.keys())
                random.seed(42)
                random.shuffle(all_filenames)

                limit = int(len(all_filenames) * 0.25)
                selected_filenames = all_filenames[:limit]

                print(f"[INFO] Hardhat Verisi Yükleniyor: {hardhat_root}")
                print(f"       Orijinal: {len(all_filenames)} -> Seçilen (%25): {len(selected_filenames)}")

                for img_name in selected_filenames:
                    full_path = os.path.join(hardhat_root, img_name)
                    if os.path.exists(full_path):
                        self.samples.append((full_path, "hardhat", img_name))
            else:
                print(f"[WARN] Hardhat CSV bulunamadı: {csv_path}")

        # -------------------------------------------------------
        # 2. TRAFFIC SIGN VERİLERİNİ YÜKLE (YOLO TXT) - HEPSİ
        # -------------------------------------------------------
        if traffic_root and os.path.exists(traffic_root):
            traffic_img_dir = os.path.join(traffic_root, "images")
            self.traffic_lbl_dir = os.path.join(traffic_root, "labels")

            if os.path.exists(traffic_img_dir) and os.path.exists(self.traffic_lbl_dir):
                traffic_imgs = [f for f in os.listdir(traffic_img_dir) if f.endswith(('.jpg', '.png'))]
                print(f"[INFO] Traffic Verisi Yükleniyor: {len(traffic_imgs)} adet (Tamamı)")

                for img_name in traffic_imgs:
                    full_path = os.path.join(traffic_img_dir, img_name)
                    self.samples.append((full_path, "traffic", None))
            else:
                print(f"[WARN] Traffic 'images' veya 'labels' klasörü yok: {traffic_root}")

        print(f"--- TOPLAM EĞİTİM ÖRNEĞİ: {len(self.samples)} ---")

        # -------------------------------------------------------
        # 3. RAM CACHE
        # -------------------------------------------------------
        if self.cache_in_ram:
            print("Seçilen resimler RAM'e yükleniyor...")
            for img_path, _, _ in self.samples:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    self.image_cache[img_path] = img

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, source, extra_info = self.samples[idx]

        # --- IMAGE ---
        if self.cache_in_ram and img_path in self.image_cache:
            image = self.image_cache[img_path].copy()
        else:
            image = cv2.imread(img_path)
            if image is None:
                image = np.zeros((512, 512, 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        h, w = image.shape[:2]

        # --- ANNOTATIONS ---
        if source == "hardhat":
            rows = self.hardhat_groups.get(extra_info)
            if rows is not None:
                for _, row in rows.iterrows():
                    label = self.CLASS_MAP.get(row["class"])
                    if label:
                        boxes.append([row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
                        labels.append(label)

        elif source == "traffic":
            label_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            label_file = os.path.join(self.traffic_lbl_dir, label_name)

            if os.path.exists(label_file):
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cls_id, xc, yc, bw, bh = map(float, parts)
                            x1 = (xc - bw / 2) * w
                            y1 = (yc - bh / 2) * h
                            x2 = (xc + bw / 2) * w
                            y2 = (yc + bh / 2) * h
                            boxes.append([x1, y1, x2, y2])
                            labels.append(3)

        # --- TENSOR & VALIDATION ---
        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[keep]
            labels = labels[keep]
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)


        #Augmentation & Normalization
        if self.transforms:
            try:
                transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
                image = transformed['image']
                boxes = torch.tensor(transformed['bboxes'], dtype=torch.float32)
                labels = torch.tensor(transformed['labels'], dtype=torch.int64)
            except:
                image = F.to_tensor(image)
        else:
            image = F.to_tensor(image)

        return image, {"boxes": boxes, "labels": labels}