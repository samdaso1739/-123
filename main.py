import time
import cv2
import mss
import numpy as np


def capture_screen(monitor_index: int = 1) -> np.ndarray:
    with mss.mss() as sct:
        if monitor_index < 1 or monitor_index >= len(sct.monitors):
            monitor_index = 1
        raw = np.array(sct.grab(sct.monitors[monitor_index]))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def classify_region(roi: np.ndarray) -> str:
    h, w, _ = roi.shape
    if h < 12 or w < 12:
        return "UNKNOWN"

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(thresh)

    char_like_count = 0
    for i in range(1, num_labels):
        _, _, cw, ch, area = stats[i]
        if 4 <= ch <= 60 and 2 <= cw <= 60 and area >= 6:
            char_like_count += 1

    color_std = float(np.std(roi))
    # 짧은 문장도 TEXT로 잡히도록 기준 완화
    if char_like_count >= 3 and color_std < 80:
        return "TEXT"
    return "IMAGE"


def detect_regions(frame: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 120)

    # 글자들을 가로로 묶어주기 위해 가로 폭을 넓힘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 8))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    fh, fw, _ = frame.shape

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 15:
            continue
        if w > fw * 0.95 and h > fh * 0.95:
            continue

        roi = frame[y : y + h, x : x + w]
        label = classify_region(roi)
        results.append((x, y, w, h, label))

    return results


def main(delay_sec: float = 3.0, output_path: str = "demo_result.png") -> None:
    print(f"{delay_sec}초 뒤 화면을 캡처합니다. 테스트할 화면을 띄워두세요.")
    time.sleep(delay_sec)

    frame = capture_screen(monitor_index=1)
    boxes = detect_regions(frame)
    vis = frame.copy()

    text_cnt = 0
    img_cnt = 0

    for idx, (x, y, w, h, label) in enumerate(boxes, start=1):
        if label == "TEXT":
            text_cnt += 1
            color = (0, 200, 0)
        else:
            img_cnt += 1
            color = (255, 100, 0)

        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            vis,
            label,
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
        print(f"  [{idx}] {label} -> 위치=({x}, {y}), 크기={w}x{h}")

    cv2.imwrite(output_path, vis)
    print(f"저장 완료: {output_path} (총 {len(boxes)}개: TEXT {text_cnt}개, IMAGE {img_cnt}개)")


if __name__ == "__main__":
    main()
