import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import torchvision.transforms.functional as F



class YoloDetectionDataset(Dataset):
    """
    Dataset V4.0 (Production Ready)
    - Fix: Corrupt images are filtered during initialization (No dummy data).
    - Fix: Unknown labels are skipped instead of being forced to 'helmet' (No data corruption).
    - Fix: Full type-safety during augmentation errors (Tensor-Tensor compatibility).
    """

    CLASS_MAP = {
        "Hardhat": 1,
        "NO-Hardhat": 2,
    }

    def __init__(self, root, transforms=None, cache_in_ram=True):
        self.root = root
        self.transforms = transforms
        self.cache_in_ram = cache_in_ram
        self.aug_error_count = 0

        csv_path = os.path.join(root, '_annotations.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        print(f"--- Preparing Dataset: {root} ---")

        # 1. Read Data
        df = pd.read_csv(csv_path)

        # 2. Clean Image List (Filter out missing/corrupt files early) 🧹
        all_img_paths = df['filename'].unique().tolist()
        self.img_paths = []

        print("Checking file integrity...")
        # Quick check for file existence.
        # Even if RAM cache is off, checking existence is mandatory.
        for img_name in all_img_paths:
            full_path = os.path.join(root, img_name)
            if os.path.exists(full_path):
                self.img_paths.append(img_name)

        # Group annotations by filename
        self.grouped_data = {k: v for k, v in df.groupby('filename')}

        # Load into RAM Cache
        self.image_cache = {}
        if self.cache_in_ram:
            print(f"Loading {len(self.img_paths)} images into RAM...")

            # Valid images list (removing corrupt ones found during read)
            valid_images = []

            for img_name in tqdm(self.img_paths, desc="RAM Cache"):
                img_path = os.path.join(self.root, img_name)

                # Read Image
                image = cv2.imread(img_path)

                # If image is None or empty, SKIP it
                if image is None or image.size == 0:
                    continue

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                self.image_cache[img_name] = image
                valid_images.append(img_name)

            # Update the main list with only valid images
            self.img_paths = valid_images
            print(f"{len(self.image_cache)} valid images cached in RAM! (Corrupt ones removed)")
        else:
            print(f"{len(self.img_paths)} files indexed (Disk Mode).")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_name = self.img_paths[idx]

        # --- 1. LOAD IMAGE ---
        if self.cache_in_ram and img_name in self.image_cache:
            image = self.image_cache[img_name].copy()
        else:
            img_path = os.path.join(self.root, img_name)
            image = cv2.imread(img_path)

            # If reading fails in Disk Mode (Rare, as we checked in init)
            if image is None:
                # Do not return dummy data! It corrupts training logic.
                # Raising an error forces the user to fix the dataset.
                raise RuntimeError(f"FATAL: Could not read image (Corrupt File): {img_path}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # --- 2. PREPARE ANNOTATIONS (Numpy) ---
        boxes = []
        labels = []

        if img_name in self.grouped_data:
            img_data = self.grouped_data[img_name]
            raw_boxes = img_data[['xmin', 'ymin', 'xmax', 'ymax']].values.astype('float32')
            class_names = img_data['class'].values

            for i, name in enumerate(class_names):
                clean_name = str(name).strip()

                # FIX: No fallback! Skip unknown classes.
                label = self.CLASS_MAP.get(clean_name)

                if label is None:
                    continue  # DO NOT TEACH UNKNOWN CLASSES (Skip)

                labels.append(label)
                boxes.append(raw_boxes[i])

        # Convert List to Numpy (Required for Albumentations)
        if len(boxes) > 0:
            boxes = np.array(boxes, dtype=np.float32)
            labels = np.array(labels, dtype=np.int64)

            # Box Validation (Ensure x2 > x1 and y2 > y1)
            valid_indices = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[valid_indices]
            labels = labels[valid_indices]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        # --- 3. AUGMENTATION ---
        if self.transforms:
            try:
                transformed = self.transforms(
                    image=image,
                    bboxes=boxes,
                    labels=labels
                )
                image_tensor = transformed['image']  # Tensor on success

                if len(transformed['bboxes']) > 0:
                    boxes_tensor = torch.as_tensor(transformed['bboxes'], dtype=torch.float32)
                    labels_tensor = torch.as_tensor(transformed['labels'], dtype=torch.int64)
                else:
                    boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
                    labels_tensor = torch.zeros((0,), dtype=torch.int64)

            except Exception as e:
                # FIX: Consistent return type on exception (Original Tensor + Original Tensor)
                image_tensor = F.to_tensor(image)

                if len(boxes) > 0:
                    boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
                    labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
                else:
                    boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
                    labels_tensor = torch.zeros((0,), dtype=torch.int64)

                self.aug_error_count += 1
                if self.aug_error_count % 100 == 0:
                    print(f"[WARN] Augmentation failed: {e}")
        else:
            # No Transforms (Validation Mode)
            image_tensor = F.to_tensor(image)
            if len(boxes) > 0:
                boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
                labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            else:
                boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
                labels_tensor = torch.zeros((0,), dtype=torch.int64)

        # --- 4. RETURN ---
        target = {
            'boxes': boxes_tensor,
            'labels': labels_tensor
        }

        return image_tensor, target
