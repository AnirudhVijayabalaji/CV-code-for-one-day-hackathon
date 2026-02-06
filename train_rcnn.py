import os, cv2, torch, torchvision
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F

# =======================
# CONFIG
# =======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 3            # change to 5–10 if GPU
BATCH_SIZE = 1       # 1 for CPU, 2–4 for GPU
LR = 1e-4

TRAIN_IMAGES = "Computer-Vision-6/train/images"
TRAIN_LABELS = "Computer-Vision-6/train/labels"

NUM_CLASSES = 12     # 11 classes + background

OUT_DIR = "rcnn_weights"
os.makedirs(OUT_DIR, exist_ok=True)

# =======================
# DATASET
# =======================
class YOLODataset(Dataset):
    def __init__(self, img_dir, label_dir):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".png",".jpeg"))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img_path = os.path.join(self.img_dir, fname)
        label_path = os.path.join(self.label_dir, os.path.splitext(fname)[0] + ".txt")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        boxes = []
        labels = []

        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    cls, x, y, bw, bh = map(float, line.strip().split())
                    x1 = (x - bw/2) * w
                    y1 = (y - bh/2) * h
                    x2 = (x + bw/2) * w
                    y2 = (y + bh/2) * h
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(cls) + 1)  # +1 for background

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}
        img = F.to_tensor(img)

        return img, target

def collate_fn(batch):
    return tuple(zip(*batch))

# =======================
# TRAIN LOOP
# =======================
def train_model(model, loader, name):
    model.to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for imgs, targets in loader:
            imgs = [img.to(DEVICE) for img in imgs]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            losses = model(imgs, targets)
            loss = sum(v for v in losses.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"[{name}] Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(loader):.4f}")

    save_path = os.path.join(OUT_DIR, f"{name}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"✅ Saved {name} weights to {save_path}")

# =======================
# MAIN
# =======================
if __name__ == "__main__":
    dataset = YOLODataset(TRAIN_IMAGES, TRAIN_LABELS)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # Faster R-CNN
    frcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    frcnn.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        frcnn.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES
    )

    # Mask R-CNN
    mrcnn = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    mrcnn.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        mrcnn.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES
    )

    print("\n🔥 Training Faster R-CNN")
    train_model(frcnn, loader, "faster_rcnn_cv6")

    print("\n🔥 Training Mask R-CNN")
    train_model(mrcnn, loader, "mask_rcnn_cv6")
