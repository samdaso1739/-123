# CLIP & Pipeline 기반 멀티모달 이미지·텍스트 분석기

Hugging Face의 `transformers` 라이브러리(CLIP 모델 및 감성 분석 파이프라인)와 `OpenCV`를 결합하여, 이미지 속 대상을 사전 학습 없이(Zero-shot) 분류하고 분석 결과를 이미지 위에 시각화하여 저장하는 오픈소스 소프트웨어입니다.

---

## 주요 기능

1. **Zero-shot 이미지 분류 (`openai/clip-vit-base-patch32`)**
   * 별도의 추가 학습 없이 사용자가 제시한 텍스트 후보군(예: 말, 강아지, 고양이, 자동차, 사람 등) 중 입력 이미지와 가장 일치하는 대상을 확률(%)로 예측합니다.
2. **텍스트 감성 분석 (`sentiment-analysis` Pipeline)**
   * 분류된 결과 문장 또는 입력된 이미지 캡션에 대해 긍정(POSITIVE) / 부정(NEGATIVE) 감성 및 신뢰도 점수를 분석합니다.
3. **OpenCV 기반 결과 시각화 (`demo_output.jpg`)**
   * 원본 이미지를 불러와 상단 예측 라벨, 확률 점수, 감성 분석 결과를 이미지 위에 텍스트로 렌더링하고 결과 파일로 자동 저장합니다.

---

## 폴더 구조

```text
member_parktaebeen/
├── ai_analyzer.py       # 메인 실행 소스코드
├── requirements.txt     # 필수 설치 라이브러리 목록
├── README.md            # 프로그램 설명 및 실행 가이드
└── sample_images/       # 테스트용 입력 이미지 및 결과 이미지 폴더
    ├── horse.jpg        # 샘플 입력 이미지
    └── demo_output.jpg  # 실행 후 생성되는 결과 이미지