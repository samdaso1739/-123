# YOLO 기반 이미지 속 물체 인식 프로그램

## 1. 프로젝트 개요
이 프로젝트는 YOLO 인공지능 모델을 활용하여 이미지 속에 있는 물체를 자동으로 인식하는 프로그램입니다.

사용자가 이미지를 입력하면 사람, 자동차, 강아지 등 사진 속 물체를 찾아내고 물체의 이름과 인식 신뢰도를 출력합니다.

## 2. 주요 기능
- 이미지 파일 불러오기
- YOLO 모델을 이용한 물체 인식
- 인식된 물체의 이름 출력
- 물체별 인식 신뢰도 표시
- 인식 결과 이미지 저장

## 3. 사용 기술 및 패키지
- Python 3.15
- Ultralytics 8.4.236 (YOLO11n)
- OpenCV 5.0.0.93

## 4. 설치 방법

requirements.txt에 명시된 패키지를 설치합니다.

pip install -r requirements.txt
## 5. 실행 방법

1. `main.py`와 `test.jpg`를 같은 폴더에 저장합니다.
2. 터미널에서 다음 명령어를 실행합니다.

```bash
python main.py
```

3. 프로그램이 이미지 속 물체를 인식합니다.
4. 인식 결과는 `result.jpg` 파일로 저장됩니다.

## 6. 실행 결과
프로그램 실행 시 이미지 속 물체의 이름과 인식 신뢰도가 출력됩니다.

![물체 인식 실행 결과](result.jpg)

예시:
- car: 87.56%
- dog: 81.07%
- person: 41.58%

## 7. 참고 자료
- Ultralytics 공식 문서: https://docs.ultralytics.com/
- OpenCV 공식 문서: https://docs.opencv.org/