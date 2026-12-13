
from ultralytics import YOLO
import cv2
import os

# YOLO 모델 불러오기
model = YOLO("yolo11n.pt")

# 이미지 경로
image_path = "test.jpg"

# 이미지 파일 존재 여부 확인
if not os.path.exists(image_path):
    print("이미지 파일을 찾을 수 없습니다.")
    exit()

# 이미지 불러오기
image = cv2.imread(image_path)

# 물체 인식 실행
results = model(image)

# 인식 결과 출력
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        object_name = model.names[class_id]

        print(f"물체: {object_name}, 정확도: {confidence:.2%}")

# 인식 결과 이미지 생성
annotated_image = results[0].plot()

# 결과 이미지 저장
cv2.imwrite("result.jpg", annotated_image)

print("물체 인식 완료!")
print("결과 이미지: result.jpg")
