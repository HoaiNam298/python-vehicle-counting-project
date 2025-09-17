import cv2
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import defaultdict
import supervision as sv
from ultralytics import YOLO

# =========================
# 1. Chọn video
# =========================
root = tk.Tk()
root.withdraw()  # ẩn cửa sổ chính

video_path = filedialog.askopenfilename(
    title="Chọn video",
    filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")]
)
if not video_path:
    print("❌ Chưa chọn video.")
    exit()

# =========================
# 2. Chọn line(s) bằng click chuột
# =========================
points = []
lines = []

def click_event(event, x, y, flags, param):
    global points, lines
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        if len(points) == 2:
            lines.append((points[0], points[1]))
            points.clear()
            cv2.destroyAllWindows()  # tạm đóng video để hỏi
            print(f"✅ Đã lấy line: {lines[-1]}")

def select_lines(video_path):
    global points, lines
    cap = cv2.VideoCapture(video_path)
    cv2.namedWindow("Chọn line")
    cv2.setMouseCallback("Chọn line", click_event)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        for line in lines:
            cv2.line(frame, line[0], line[1], (0, 255, 0), 2)
        for pt in points:
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)

        cv2.imshow("Chọn line", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            if points:
                lines.append((points[0], points[1]))
                points.clear()
            break

    cap.release()
    cv2.destroyAllWindows()

# Chọn line đầu tiên
select_lines(video_path)

# Hỏi có chọn line thứ 2 không
if len(lines) == 1:
    add_second = messagebox.askyesno("Line thứ 2", "Bạn có muốn chọn line thứ 2 không?")
    if add_second:
        select_lines(video_path)

print(f"✅ Tổng số line đã chọn: {len(lines)}")

# =========================
# 3. Load YOLO model
# =========================
model = YOLO("yolov8n.pt")  # model nhẹ

# =========================
# 4. Chuẩn bị tracking
# =========================
track_history = defaultdict(lambda: [])
crossed_lines = [set() for _ in lines]

# =========================
# 5. Chuẩn bị video output
# =========================
video_info = sv.VideoInfo.from_video_path(video_path)
output_dir = os.path.join(os.path.dirname(video_path), "Outputvideo")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "output_count.mp4")

cap = cv2.VideoCapture(video_path)
with sv.VideoSink(output_path, video_info) as sink:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            classes=[2, 3, 5, 7],  # Car, Motorcycle, Bus, Truck
            persist=True,
            tracker="bytetrack.yaml",
            device="cpu"
        )

        boxes = results[0].boxes.xywh.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist() if results[0].boxes.id is not None else []

        annotated_frame = results[0].plot()

        # =========================
        # Kiểm tra crossing các line
        # =========================
        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            cx, cy = float(x), float(y)
            for i, line in enumerate(lines):
                (x1, y1), (x2, y2) = line
                # check line ngang
                if min(x1, x2) < cx < max(x1, x2) and abs(cy - y1) < 5:
                    if track_id not in crossed_lines[i]:
                        crossed_lines[i].add(track_id)

        # =========================
        # Vẽ line và count
        # =========================
        for i, line in enumerate(lines):
            (x1, y1), (x2, y2) = line
            color = (0, 255, 0) if i == 0 else (0, 0, 255)
            cv2.line(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f"Line {i+1}: {len(crossed_lines[i])}",
                        (10, 30 + i*40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Vehicle Counting", annotated_frame)
        sink.write_frame(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Video đã lưu: {output_path}")
