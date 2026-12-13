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
    if h < 15 or w < 15:
        return "UNKNOWN"

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(thresh)

    char_like_count = 0
    for i in range(1, num_labels):
        _, _, cw, ch, area = stats[i]
        if 6 <= ch <= 40 and 2 <= cw <= 40 and area >= 12:
            char_like_count += 1

    color_std = float(np.std(roi))
    if char_like_count >= 5 and color_std < 65:
        return "TEXT"
    return "IMAGE"


def detect_regions(frame: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 60 or h < 30:
            continue
        if w > frame.shape[1] * 0.95 and h > frame.shape[0] * 0.95:
            continue

        roi = frame[y : y + h, x : x + w]
        results.append((x, y, w, h, classify_region(roi)))

    return results


def main(delay_sec: float = 2.0, output_path: str = "demo_result.png") -> None:
    print(f"{delay_sec}초 뒤 화면을 캡처합니다. 테스트할 화면을 띄워두세요.")
    time.sleep(delay_sec)

    frame = capture_screen(monitor_index=1)
    boxes = detect_regions(frame)
    vis = frame.copy()

    for x, y, w, h, label in boxes:
        color = (0, 200, 0) if label == "TEXT" else (255, 100, 0)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            vis,
            label,
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    cv2.imwrite(output_path, vis)
    print(f"저장 완료: {output_path} (감지된 영역 수: {len(boxes)})")


if __name__ == "__main__":
    main()
