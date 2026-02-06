
from roboflow import Roboflow
rf = Roboflow(api_key="EjGHHveZILYL5DFxcxcY")
project = rf.workspace("computer-vision-pjc0h").project("computer-vision-m6nwa")
version = project.version(2)
dataset = version.download("yolov11")
                