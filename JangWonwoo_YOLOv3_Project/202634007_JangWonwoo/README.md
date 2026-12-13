# YOLOv3를 활용한 책상 위 사물 검출

**작성자: 장원우 / 학번: 202634007**

## 1. 프로젝트 개요

스마트폰으로 촬영한 책상 사진에서 사물을 찾아 이름과 검출 점수를 표시하는 Python 프로그램입니다. 오픈소스SW 수업에서 제공된 `detect_yolo.py`를 바탕으로 이미지 경로, 검출 임계값, 입력 크기, 중복 박스 제거 방식과 결과 저장 기능을 수정했습니다.

OpenCV의 DNN 모듈로 사전 학습된 YOLOv3 모델을 실행합니다. 모델을 직접 학습한 프로젝트가 아니라, 기존 모델을 자신의 사진에 적용하고 검출 결과를 확인하는 프로젝트입니다. 팀원별 독립 프로젝트 중 장원우의 개인 프로젝트에 해당합니다.

## 2. 주요 기능

- 스마트폰 사진을 읽어 COCO 80개 클래스에 해당하는 사물을 검출합니다.
- 검출된 사물에 바운딩 박스, 클래스 이름, 검출 점수를 표시합니다.
- 같은 클래스에서 겹치는 후보 박스는 NMS로 줄입니다.
- 결과를 이미지 파일로 저장하고, 검출 목록을 터미널에 출력합니다.
- 모델 추론은 CPU로 실행하므로 별도 GPU 설정이 필요하지 않습니다.

## 3. 데모 및 실행 결과

직접 촬영한 노트북, 물병, 보조배터리, 책이 놓인 책상 사진을 사용했습니다.

![YOLOv3 책상 위 사물 검출 결과](Lab14_result.jpg)

| 검출 클래스 | 사진 속 대상 | 표시 점수 |
|---|---|---:|
| laptop | 노트북 | 1.00 |
| bottle | 물병 | 1.00 |
| diningtable | 책상에 대해 모델이 출력한 분류 | 0.77 |

점수는 소수점 둘째 자리까지 반올림한 모델 출력값입니다. `1.00`이라는 표시는 모델의 정확도가 100%라는 뜻이 아닙니다. `diningtable` 박스는 책상 전체에 정확하게 맞지 않으며, 사진 속 책은 최종 설정에서 검출되지 않았습니다. 보조배터리는 COCO 80개 클래스에 독립적인 항목이 없습니다.

## 4. 사용 환경과 패키지

| 항목 | 버전 또는 설정 |
|---|---|
| Python | 3.12 |
| opencv-python-headless | 4.11.0.86 |
| NumPy | 2.3.5 |
| 모델 | YOLOv3, COCO 80개 클래스 사전 학습 가중치 |
| 추론 장치 | CPU |

`pathlib`은 Python 표준 라이브러리이므로 별도 설치가 필요하지 않습니다. 프로그램은 `cv2.imshow()` 대신 결과 파일을 저장하므로 GUI가 없는 환경에서도 사용할 수 있습니다.

프로젝트 폴더에서 다음 명령으로 패키지를 설치합니다.

```bash
python -m pip install -r requirements.txt
```

OpenCV 4.11을 지정한 이유는 수업 코드의 Darknet 모델 로딩 함수인 `cv2.dnn.readNetFromDarknet()`을 사용하기 위해서입니다. 같은 환경에 `opencv-python`과 `opencv-python-headless`를 함께 설치하지 않는 것이 좋습니다.

## 5. 파일 구성

- `detect_yolo.py`: 수업 제공 코드를 수정한 실행 파일
- `requirements.txt`: 설치할 패키지와 버전
- `desk.jpg`: 직접 촬영한 입력 사진
- `Lab14_result.jpg`: 실제 실행 결과
- `coco.names`: 클래스 이름 목록
- `yolov3.cfg`: YOLOv3 모델 구조 설정
- `yolov3.weights`: 별도 다운로드가 필요한 사전 학습 가중치
- `README.md`: 프로젝트 설명과 실행 방법

`yolov3.weights`는 약 237 MiB이므로 일반 Git 커밋에 포함하지 않고 별도로 다운로드합니다. 이 파일은 `.gitignore`에서도 제외했습니다.

## 6. 실행 방법

### 6.1 저장소 내려받기

```bash
git clone https://github.com/samdaso1739/-123.git
cd ./-123/JangWonwoo_YOLOv3_Project/202634007_JangWonwoo
```

위 경로는 이 개인 폴더가 팀 저장소의 `main` 브랜치에 반영된 이후 사용할 수 있습니다.

### 6.2 모델 가중치 준비

아래 주소에서 가중치를 다운로드한 뒤 `detect_yolo.py`와 같은 폴더에 `yolov3.weights`라는 이름으로 저장합니다.

- 기본 다운로드: https://pjreddie.com/media/files/yolov3.weights
- 수업자료에 제시된 대체 다운로드: https://github.com/patrick013/Object-Detection---Yolov3/blob/master/model/yolov3.weights

Git Bash 등 `curl`을 사용할 수 있는 터미널에서는 다음 명령으로 받을 수 있습니다.

```bash
curl -L https://pjreddie.com/media/files/yolov3.weights -o yolov3.weights
```

다운로드한 파일이 HTML 웹페이지가 아닌 실제 모델 파일인지 확인합니다. 설정 파일과 클래스 목록도 누락되었다면 아래 주소에서 원본을 다운로드합니다.

- 설정: https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
- 클래스 목록: https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names

### 6.3 프로그램 실행

```bash
python detect_yolo.py
```

실행이 완료되면 같은 폴더에 `Lab14_result.jpg`가 생성됩니다. 별도의 숫자 입력이나 명령행 인자는 필요하지 않습니다. 사진을 교체하려면 새 사진을 `desk.jpg`로 저장합니다.

## 7. 수업 코드에서 수정한 부분

| 항목 | 수업 코드 | 이 프로그램 |
|---|---|---|
| 입력 사진 | 예제 강아지 사진 | 직접 촬영한 책상 사진 |
| 파일 경로 | 현재 터미널 위치 기준 상대 경로 | Python 파일이 있는 폴더 기준 경로 |
| 입력 크기 | 416 × 416 | 608 × 608 |
| 검출 임계값 | 0.50 | 0.35 |
| NMS 임계값 | 0.40 | 0.30 |
| NMS 처리 | 모든 클래스 후보를 함께 처리 | 클래스별로 나누어 처리 |
| 출력 레이어 | 레이어 인덱스로 이름 조회 | `getUnconnectedOutLayersNames()` 사용 |
| 결과 표시 | 별도 창으로 표시 | 이미지 파일 저장 및 점수 표시 |

입력 크기와 임계값을 바꾸어 비교했습니다. 832 × 832와 검출 임계값 0.30 설정에서는 `bed` 오검출과 중복된 식탁 후보가 나타났습니다. 최종적으로 608 × 608, 검출 임계값 0.35, NMS 임계값 0.30을 사용했습니다. 입력 크기를 키우거나 임계값을 낮춘다고 항상 더 좋은 결과가 나오지는 않았습니다.

## 8. 처리 과정

1. `cv2.imread()`로 사진을 읽습니다.
2. `cv2.dnn.blobFromImage()`로 픽셀값을 정규화하고 모델 입력 크기로 변환합니다.
3. `cv2.dnn.readNetFromDarknet()`으로 모델 구조와 가중치를 읽습니다.
4. `net.forward()`로 검출 후보를 계산합니다.
5. 검출 점수가 0.35보다 큰 후보를 모읍니다.
6. `cv2.dnn.NMSBoxes()`로 같은 클래스에서 겹치는 후보를 줄입니다.
7. 클래스 이름과 점수를 그린 결과를 저장합니다.

## 9. 한계와 개선 방향

현재 모델은 COCO 80개 클래스만 구분하므로 사진 속 모든 물체에 이름을 붙일 수는 없습니다. 또한 사물의 각도, 조명, 배경과 입력 크기에 따라 박스 위치와 분류가 달라집니다. 책상은 `diningtable`로 분류되었고 박스가 넓게 잡혔으며, 책은 놓쳤습니다.

앞으로 여러 사진에서 결과를 비교하고, 입력 비율을 유지하는 전처리나 임계값 조절 기능을 추가할 수 있습니다. 이러한 기능은 현재 코드에는 구현되어 있지 않습니다.

## 10. 참고 자료 및 출처

- 가천대학교 오픈소스SW 14주차 강의자료 `14_opencv2.pdf`
- 사이버캠퍼스 제공 소스 코드 `detect_yolo.py`를 수정하여 사용
- YOLOv3 논문: https://arxiv.org/abs/1804.02767
- Darknet 원본 프로젝트: https://github.com/pjreddie/darknet
- 모델 및 학습 가중치: https://pjreddie.com/darknet/yolo/
- OpenCV: https://opencv.org/
- NumPy: https://numpy.org/
- 입력 사진: 장원우 직접 촬영

AI 도구를 코드 수정, 파라미터 비교 실행 및 문서 정리에 활용했습니다. 결과 이미지는 YOLOv3 실제 추론으로 생성했습니다.

수업 제공 코드의 수정본이며, 원본 코드의 별도 라이선스는 확인되지 않았습니다. 외부 코드와 모델을 재배포할 때는 해당 출처의 이용 조건을 확인해야 합니다.
