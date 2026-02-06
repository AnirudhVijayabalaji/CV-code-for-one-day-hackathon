from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="Computer-Vision-2/data.yaml",
    epochs=10,          # fast
    imgsz=512,          # smaller image
    batch=8,            # safer for RAM
    freeze=10,          # freeze backbone layers (speed boost)
    name="yolov11_local_fast"
)
