import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import box_iou
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.dataset import YoloDetectionDataset
import os
import sys
import time
from tqdm import tqdm

# --- RTX OPTIMIZATIONS (Keep TF32 enabled, it is safe) ---
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

sys.stdout.reconfigure(encoding='utf-8')

# --- SETTINGS (SAFE MODE) ---
# Reduced Batch Size because Float32 consumes more VRAM.
BATCH_SIZE = 4
ACCUMULATION_STEPS = 3  # 2 -> 3 (Effective Batch = 4x3 = 12)
EPOCHS = 20
LEARNING_RATE = 0.00005  # 5e-5 (Safer starting rate)
NUM_WORKERS = 0

# --- CHECKPOINT SETTINGS ---
RESUME_TRAINING = True
CHECKPOINT_PATH = "hardhat_last_checkpoint.pth"


def collate_fn(batch):
    """Custom collate function for batches of variable size."""
    return tuple(zip(*batch))


def get_train_transform():
    """Augmentations for Training"""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.3))


def get_valid_transform():
    """Transformations for Validation (Only Normalize)"""
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def save_checkpoint(model, optimizer, scheduler, epoch, best_f1, filename):
    """Saves the current training state."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_f1': best_f1
    }
    torch.save(checkpoint, filename)


def evaluate_model(model, data_loader, device):
    """Calculates Validation Metrics (Precision, Recall, F1 Score)"""
    model.eval()
    true_positives = 0
    false_positives = 0
    total_gt = 0

    print("\n>>> Running Validation...", flush=True)

    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Validation", leave=False):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            outputs = model(images)

            for i, output in enumerate(outputs):
                gt_boxes = targets[i]['boxes']
                gt_labels = targets[i]['labels']
                total_gt += len(gt_boxes)

                # Filter predictions by score
                keep = output['scores'] > 0.05
                pred_boxes = output['boxes'][keep]
                pred_labels = output['labels'][keep]
                pred_scores = output['scores'][keep]

                if len(pred_boxes) == 0:
                    continue

                if len(gt_boxes) == 0:
                    false_positives += len(pred_boxes)
                    continue

                # Sort predictions by confidence
                sorted_indices = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[sorted_indices]
                pred_labels = pred_labels[sorted_indices]

                # Calculate IOU (Intersection over Union)
                iou_matrix = box_iou(pred_boxes, gt_boxes)
                matched_gt_indices = set()

                for box_idx in range(len(pred_boxes)):
                    iou_scores = iou_matrix[box_idx]
                    # Mask already matched ground truths
                    for matched_idx in matched_gt_indices:
                        iou_scores[matched_idx] = -1.0

                    best_iou, best_gt_idx = torch.max(iou_scores, dim=0)

                    # Threshold for valid detection: IOU > 0.5
                    if best_iou > 0.5 and (best_gt_idx.item() not in matched_gt_indices):
                        if pred_labels[box_idx] == gt_labels[best_gt_idx]:
                            true_positives += 1
                            matched_gt_indices.add(best_gt_idx.item())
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

    # TensorBoard Reset
    writer = SummaryWriter(log_dir="runs/hardhat_experiment_fp32")

    print(f"=" * 80)
    print(f"HARDHAT DETECTION - SAFE MODE (Float32, No AMP)")
    print(f"=" * 80)
    print(f"Device: {device}")
    print(f"LR: {LEARNING_RATE}")
    print(f"Batch: {BATCH_SIZE} (Accum: {ACCUMULATION_STEPS})")

    # --- DATASET SETUP ---
    train_path = r"C:\Users\keles\Downloads\archive (4)\train\train"
    valid_path = r"C:\Users\keles\Downloads\archive (4)\valid\valid"

    train_dataset = YoloDetectionDataset(train_path, transforms=get_train_transform(), cache_in_ram=True)
    valid_dataset = YoloDetectionDataset(valid_path, transforms=get_valid_transform(), cache_in_ram=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False
    )

    # --- MODEL SETUP ---
    model = FasterRCNN(
        resnet_fpn_backbone(backbone_name='resnet50', weights='DEFAULT'),
        num_classes=3
    )
    model.to(device)

    # AMP SCALER DISABLED (Potential source of NaN errors)
    # scaler = torch.amp.GradScaler('cuda')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0005)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )

    # --- RESUME TRAINING ---
    start_epoch = 0
    best_f1 = 0
    if RESUME_TRAINING and os.path.exists(CHECKPOINT_PATH):
        print(f"\n🔄 Loading Checkpoint...")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_f1 = checkpoint['best_f1']
    else:
        print("\nStarting Training from Scratch...")

    patience_counter = 0
    alpha = 0.1
    global_step = start_epoch * len(train_loader)

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss = 0
        batch_count = 0
        epoch_start = time.time()

        mov_loss = 0.0
        mov_cls = 0.0
        mov_box = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", ncols=120)
        optimizer.zero_grad()

        for i, (images, targets) in enumerate(pbar):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            # NO AMP (Mixed Precision Disabled - Using Full Precision)
            loss_dict = model(images, targets)

            loss_classifier = loss_dict['loss_classifier'].item()
            loss_box_reg = loss_dict['loss_box_reg'].item()
            loss_total = sum(loss for loss in loss_dict.values())
            loss_reduced = loss_total / ACCUMULATION_STEPS

            # NaN Check (If this triggers, there is a serious data issue)
            if torch.isnan(loss_reduced):
                print(f"\n❌ FATAL ERROR: Loss became NaN! Batch: {i}")
                print(f"Loss Dict: {loss_dict}")
                optimizer.zero_grad()
                continue

            # No Scaler, Direct Backward
            loss_reduced.backward()

            if (i + 1) % ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()  # No scaler.step
                optimizer.zero_grad()

            epoch_loss += loss_reduced.item() * ACCUMULATION_STEPS
            batch_count += 1
            global_step += 1

            if i % 50 == 0:  # Logging Frequency
                writer.add_scalar('Loss/Train', loss_total.item(), global_step)
                writer.add_scalar('Loss/Classifier', loss_classifier, global_step)
                writer.add_scalar('Loss/BoxReg', loss_box_reg, global_step)
                writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], global_step)

            if batch_count == 1:
                mov_loss = loss_total.item()
                mov_cls = loss_classifier
                mov_box = loss_box_reg
            else:
                mov_loss = mov_loss * (1 - alpha) + loss_total.item() * alpha
                mov_cls = mov_cls * (1 - alpha) + loss_classifier * alpha
                mov_box = mov_box * (1 - alpha) + loss_box_reg * alpha

            pbar.set_postfix({
                'loss': f'{mov_loss:.3f}',
                'cls': f'{mov_cls:.3f}',
                'box': f'{mov_box:.3f}',
                'lr': f"{optimizer.param_groups[0]['lr']:.1e}"
            })

        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        epoch_time = (time.time() - epoch_start) / 60

        prec, rec, f1 = evaluate_model(model, valid_loader, device)

        writer.add_scalar('Metrics/F1_Score', f1, epoch)
        writer.add_scalar('Metrics/Precision', prec, epoch)
        writer.add_scalar('Metrics/Recall', rec, epoch)

        print(f"\n{'=' * 80}")
        print(f"✅ EPOCH {epoch + 1} RESULTS (Duration: {epoch_time:.1f} min)")
        print(f"   Training Loss: {avg_loss:.4f}")
        print(f"   F1 Score     : {f1:.4f}")
        print(f"   LR           : {optimizer.param_groups[0]['lr']:.6f}")
        print(f"{'=' * 80}\n")

        scheduler.step(avg_loss)
        save_checkpoint(model, optimizer, scheduler, epoch, best_f1, CHECKPOINT_PATH)

        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            save_checkpoint(model, optimizer, scheduler, epoch, best_f1, "hardhat_best.pth")
            print(f"New Best Model! (F1: {f1:.4f})\n")
        else:
            patience_counter += 1
            if patience_counter >= 5:
                print(f"🛑 EARLY STOPPING.")
                break

    writer.close()
    torch.save(model.state_dict(), "hardhat_final.pth")
    print("✅ TRAINING FINISHED.")


if __name__ == "__main__":
    main()