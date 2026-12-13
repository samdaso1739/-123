# Adapted from the detect_yolo.py provided in Cyber Campus.
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CONF, NMS, SIZE = 0.35, 0.30, 608  # Tuned for this desk photo.
img = cv2.imread(str(ROOT / "desk.jpg"))
if img is None:
    raise FileNotFoundError("Place desk.jpg beside detect_yolo.py")
height, width = img.shape[:2]
with open(ROOT / "coco.names", encoding="utf-8") as f:
    classes = [line.strip() for line in f]
net = cv2.dnn.readNetFromDarknet(
    str(ROOT / "yolov3.cfg"), str(ROOT / "yolov3.weights"))
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
blob = cv2.dnn.blobFromImage(
    img, 1 / 255, (SIZE, SIZE), swapRB=True, crop=False)
net.setInput(blob)
outs = net.forward(net.getUnconnectedOutLayersNames())

boxes, scores, ids = [], [], []
for out in outs:
    for detection in out:
        cls = int(np.argmax(detection[5:]))
        score = float(detection[5 + cls])
        if score > CONF:
            cx, cy, w, h = detection[:4] * [width, height, width, height]
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
            scores.append(score)
            ids.append(cls)

# Suppress overlapping boxes separately for each class.
keep = []
for cls in sorted(set(ids)):
    group = [i for i, value in enumerate(ids) if value == cls]
    selected = cv2.dnn.NMSBoxes(
        [boxes[i] for i in group], [scores[i] for i in group], CONF, NMS)
    keep.extend(group[int(j)] for j in np.array(selected).reshape(-1))

for i in keep:
    x, y, w, h = boxes[i]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width - 1, x + w), min(height - 1, y + h)
    color = (40, 210, 60) if classes[ids[i]] == "laptop" else (0, 170, 255)
    label = f"{classes[ids[i]]}: {scores[i]:.2f}"
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    top = max(0, y1 - th - 14)
    cv2.rectangle(img, (x1, top), (x1 + tw + 12, top + th + 14), color, -1)
    cv2.putText(img, label, (x1 + 6, top + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    print(label, boxes[i])

cv2.imwrite(str(ROOT / "Lab14_result.jpg"), img)
print(f"Saved Lab14_result.jpg | {len(keep)} objects")
