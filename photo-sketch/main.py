"""사진을 연필 스케치로 변환: python main.py input.jpg -o result.jpg"""
import argparse
import sys

import cv2
import numpy as np


def to_sketch(image, blur=21):
    """흑백 이미지를 흐린 복사본으로 나누어 윤곽선만 남긴다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    soft = cv2.GaussianBlur(gray, (blur, blur), 0)
    return cv2.divide(gray, soft, scale=256)


def main():
    parser = argparse.ArgumentParser(description="사진 스케치 변환기")
    parser.add_argument("input", help="입력 이미지 경로")
    parser.add_argument("-o", "--output", default="result.jpg", help="저장 경로")
    parser.add_argument("-b", "--blur", type=int, default=21,
                        help="3 이상의 홀수 (클수록 선이 진함)")
    args = parser.parse_args()
    if args.blur < 3 or args.blur % 2 == 0:
        sys.exit("--blur는 3 이상의 홀수여야 합니다.")

    # 한글 경로도 처리할 수 있도록 imdecode / imencode 사용
    try:
        data = np.fromfile(args.input, dtype=np.uint8)
    except OSError:
        sys.exit(f"파일을 열 수 없습니다: {args.input}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        sys.exit(f"이미지를 읽을 수 없습니다: {args.input}")

    ext = "." + args.output.rsplit(".", 1)[-1]
    cv2.imencode(ext, to_sketch(image, args.blur))[1].tofile(args.output)
    print(f"저장 완료: {args.output}")


if __name__ == "__main__":
    main()
