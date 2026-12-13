# 사진 스케치 변환기

## 프로젝트 개요
사진을 연필 스케치 느낌의 흑백 이미지로 바꾸는 도구입니다.

## 데모
| 원본 | 결과 |
|---|---|
| ![원본](input.jpg) | ![결과](result.jpg) |

예시 사진: NASA 우주비행사 사진 (scikit-image의 `data.astronaut()`)

## 패키지와 설치
Python 3.12 이상, opencv-python 5.0.0.93, numpy 2.5.4

    pip install -r requirements.txt

## 실행 방법
    python main.py input.jpg -o result.jpg
    python main.py input.jpg -b 41    # 더 진한 선