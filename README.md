# 그림과 텍스트 구분하기 - 202434614 - 박정빈

컴퓨터 화면을 캡처하여 **텍스트(TEXT) 영역**과 **그림(IMAGE) 영역**을 구분해 박스로 표시하는 오픈소스 프로젝트입니다.

## 프로젝트 개요
- 화면을 캡처한 뒤 엣지(Canny)와 윤곽선(Contour)으로 후보 영역을 찾습니다.
- 연결 요소 크기/개수와 색상 표준편차를 기준으로 `TEXT`(초록색 박스)와 `IMAGE`(파란색 박스)를 구별합니다.

## 데모 및 예시
- 실행 후 생성되는 결과 이미지(`demo_result.png`)에서 텍스트와 그림 영역이 구분되어 표시됩니다.

## 사용한 패키지 및 버전
- `mss` (설치 후 `pip show mss`로 버전 확인)
- `opencv-python` (설치 후 `pip show opencv-python`로 버전 확인)
- `numpy` (설치 후 `pip show numpy`로 버전 확인)

설치 방법:
```bash
pip install mss opencv-python numpy
```
![데모 결과](demo_result.png)
## photo-sketch - 202633977 - 윤재원
사진을 연필 스케치로 바꾸는 도구입니다. 자세한 설명은 photo-sketch 폴더를 참고하세요.

## YOLOv3 사물 검출 - 202634007 - 장원우

스마트폰으로 촬영한 책상 사진에서 노트북, 물병 등의 사물을 검출하는 프로그램입니다. OpenCV와 YOLOv3를 사용하며, 검출 임계값과 NMS 파라미터를 조정했습니다.

[프로젝트 설명과 실행 방법](JangWonwoo_YOLOv3_Project/202634007_JangWonwoo/README.md)
