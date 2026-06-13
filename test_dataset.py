from torch.utils.data import DataLoader
from src.dataset import YoloDetectionDataset

def collate_fn(batch):
    return tuple(zip(*batch))

dataset = YoloDetectionDataset(
    root_dir="C:/Users/keles/PycharmProjects/PythonProject1/dataset/train"
)


dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

print("Testing DataLoader...")

for images, targets in dataloader:
    print("Batch OK")
    print("Image count in batch:", len(images))

    # First image shape
    print("Image shape:", images[0].shape)

    # Target örneği
    print("Target 0 keys:", targets[0].keys())
    print("Boxes:", targets[0]["boxes"])
    print("Labels:", targets[0]["labels"])
    print("Area:", targets[0]["area"])
    print("IsCrowd:", targets[0]["iscrowd"])

    print("Test completed successfully.")
    break
