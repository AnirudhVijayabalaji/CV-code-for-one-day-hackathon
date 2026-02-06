import os, cv2, random
import torch, torchvision
from ultralytics import YOLO
from inference import get_model

# =======================
# CONFIG
# =======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CV6_TEST_IMAGES = "Computer-Vision-6/test/images"

RF_V11_MODEL_ID = "computer-vision-m6nwa/2"
RF_V12_MODEL_ID = "computer-vision-m6nwa/6"
RF_V4_MODEL_ID  = "computer-vision-m6nwa/4"

LOCAL_V11_WEIGHTS = "runs/detect/yolov11_local_fast/weights/best.pt"
LOCAL_V12_WEIGHTS = "runs/detect/yolov12_local_fast/weights/best.pt"

OUT_DIR = "results/visuals"
os.makedirs(OUT_DIR, exist_ok=True)

# =======================
# ADAPTERS
# =======================
def preds_local_yolo(model, img):
    res = model.predict(source=img, conf=0.25, verbose=False)[0]
    out = []
    if res.boxes is None:
        return out
    for b in res.boxes:
        cls = int(b.cls.item())
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append([cls, x1, y1, x2, y2])
    return out

def preds_rf(model, img):
    res = model.infer(img)[0]
    out = []
    for p in res.predictions:
        cls = int(p.class_id)
        x, y, w, h = p.x, p.y, p.width, p.height
        out.append([cls, x-w/2, y-h/2, x+w/2, y+h/2])
    return out

def preds_frcnn(model, img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.as_tensor(rgb/255.0, dtype=torch.float32).permute(2,0,1).to(DEVICE)
    with torch.no_grad():
        out = model([t])[0]
    preds = []
    for i in range(len(out["boxes"])):
        if out["scores"][i].item() < 0.5:
            continue
        cls = int(out["labels"][i].item()) - 1
        x1, y1, x2, y2 = out["boxes"][i].cpu().numpy().tolist()
        preds.append([cls, x1, y1, x2, y2])
    return preds

def preds_mrcnn(model, img):
    return preds_frcnn(model, img)

# =======================
# VISUALIZER
# =======================
def draw_preds(img, preds, name):
    vis = img.copy()
    for cls, x1, y1, x2, y2 in preds:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, str(cls), (x1, max(15, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.putText(vis, name, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    return vis

# =======================
# LOAD MODELS
# =======================
def load_models():
    models = []

    models.append(("YOLOv11 Local", preds_local_yolo, YOLO(LOCAL_V11_WEIGHTS)))
    models.append(("YOLOv12 Local", preds_local_yolo, YOLO(LOCAL_V12_WEIGHTS)))

    models.append(("YOLOv11 Roboflow", preds_rf, get_model(RF_V11_MODEL_ID)))
    models.append(("YOLOv12 Roboflow", preds_rf, get_model(RF_V12_MODEL_ID)))
    models.append(("Roboflow v4", preds_rf, get_model(RF_V4_MODEL_ID)))

    frcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT").to(DEVICE).eval()
    mrcnn = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT").to(DEVICE).eval()

    models.append(("Faster R-CNN", preds_frcnn, frcnn))
    models.append(("Mask R-CNN", preds_mrcnn, mrcnn))

    return models

# =======================
# MAIN
# =======================
if __name__ == "__main__":
    models = load_models()

    files = [f for f in os.listdir(CV6_TEST_IMAGES) if f.lower().endswith((".jpg",".png",".jpeg"))]
    fn = random.choice(files)

    img_path = os.path.join(CV6_TEST_IMAGES, fn)
    img = cv2.imread(img_path)

    print(f"\n🎯 Using random image: {fn}")

    for name, get_preds, model in models:
        print(f"   Running {name}...")
        preds = get_preds(model, img)
        vis = draw_preds(img, preds, name)

        out_path = os.path.join(OUT_DIR, f"{name.replace(' ', '_')}_{fn}")
        cv2.imwrite(out_path, vis)
        print(f"   ✅ Saved: {out_path}")

    print(f"\n📁 All visual results saved in: {OUT_DIR}")
