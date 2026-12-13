import sys
import cv2
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, pipeline

class MultiModalAnalyzer:
    def __init__(self):
        # 12주차 강의안: CLIP 모델 로드 (Zero-shot 이미지 분류)
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # 12주차 강의안: Sentiment Analysis 파이프라인
        self.sentiment_pipe = pipeline("sentiment-analysis")

    def classify_image(self, image_path, labels):
        # 13주차 강의안: OpenCV로 이미지 로드 및 RGB 변환
        bgr_img = cv2.imread(image_path)
        if bgr_img is None:
            raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
        
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)

        inputs = self.clip_processor(text=labels, images=pil_img, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]

        results = {label: float(prob) for label, prob in zip(labels, probs)}
        best_label = max(results, key=results.get)

        # 결과 텍스트를 이미지에 그려서 저장 (데모용)
        cv2.rectangle(bgr_img, (10, 10), (480, 55), (0, 0, 0), -1)
        cv2.putText(
            bgr_img,
            f"Best: {best_label} ({results[best_label]*100:.1f}%)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        cv2.imwrite("sample_images/demo_output.jpg", bgr_img)
        return results

    def analyze_caption_sentiment(self, text):
        return self.sentiment_pipe(text)[0]

if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "sample_images/horse.jpg"
    candidate_labels = ["a photo of a horse", "a photo of a dog", "a photo of a car", "a photo of a person"]

    analyzer = MultiModalAnalyzer()
    
    print("=== 1. Zero-shot Image Classification ===")
    scores = analyzer.classify_image(img_path, candidate_labels)
    for k, v in scores.items():
        print(f"- {k}: {v*100:.2f}%")

    print("\n=== 2. Caption Sentiment Analysis ===")
    sample_text = "Learning Hugging Face and OpenCV is really fun and useful!"
    sentiment = analyzer.analyze_caption_sentiment(sample_text)
    print(f"Input: '{sample_text}' -> {sentiment['label']} ({sentiment['score']:.4f})")