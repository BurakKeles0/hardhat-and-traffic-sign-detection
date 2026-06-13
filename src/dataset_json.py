import torch
import os
import json
import cv2
from torch.utils.data import Dataset


class CorrectedJSONDataset(Dataset):
    def __init__(self, root_dir, transforms=None):
        """
        Frontend tarafından 'fixed' klasörüne kaydedilen .json ve .jpg dosyalarını okur.
        """
        self.root_dir = root_dir
        self.transforms = transforms

        # Sadece .jpg dosyalarını listele
        self.imgs = [f for f in os.listdir(root_dir) if f.endswith('.jpg')]

        # Sınıf Haritası
        self.class_map = {
            "Hardhat": 1,
            "No-Hardhat": 2,
            "Traffic": 3
        }

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        # 1. Resim Yükle
        img_name = self.imgs[idx]
        img_path = os.path.join(self.root_dir, img_name)

        # İlgili JSON dosyasını bul
        json_name = img_name.replace(".jpg", ".json")
        json_path = os.path.join(self.root_dir, json_name)

        img = cv2.imread(img_path)
        if img is None:
            # Bozuk resim gelirse boş tensor dön
            return torch.zeros((3, 512, 512)), {"boxes": torch.zeros((0, 4)),
                                                "labels": torch.zeros((0,), dtype=torch.int64)}

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []

        # 2. JSON Oku ve Parse Et
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                try:
                    data = json.load(f)
                    # Bazen JSON liste yerine dict gelebilir
                    if isinstance(data, dict): data = [data]

                    for obj in data:
                        if 'box' in obj and 'label' in obj:
                            box = obj['box']
                            label_str = obj['label']

                            if label_str in self.class_map:
                                labels.append(self.class_map[label_str])
                                boxes.append(box)
                except Exception as e:
                    print(f"JSON Okuma Hatası ({json_name}): {e}")

        # 3. Tensor Dönüşümleri
        target = {}
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

            # Hatalı kutuları (x1 >= x2) temizle
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[keep]
            labels = labels[keep]

            target["boxes"] = boxes
            target["labels"] = labels
            target["area"] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        else:
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)
            target["area"] = torch.tensor([])

        target["image_id"] = torch.tensor([idx])
        target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)

        # 4. Transformasyonlar (Augmentation)
        if self.transforms:
            try:
                if len(boxes) > 0:
                    transformed = self.transforms(image=img, bboxes=boxes, labels=labels)
                    img = transformed['image']
                    target['boxes'] = torch.as_tensor(transformed['bboxes'], dtype=torch.float32)
                    target['labels'] = torch.as_tensor(transformed['labels'], dtype=torch.int64)
                else:
                    transformed = self.transforms(image=img)
                    img = transformed['image']
            except Exception as e:
                # Transform hatası olursa ham resmi çevir
                from torchvision.transforms import functional as F
                img = F.to_tensor(img)

        return img, target