from ultralytics import YOLO

model = YOLO("yolo12n.pt")

model.train(
    data="Computer-Vision-6/data.yaml",
    epochs=10,          # fast
    imgsz=512,
    batch=8,
    freeze=10,
    name="yolov12_local_fast"
)
