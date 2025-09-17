import cv2
from collections import defaultdict
import supervision as sv
from ultralytics import YOLO
import os

# ========================
# 1. Load YOLOv8 model
# ========================
model = YOLO("yolov8n.pt")  # model nhẹ

# ========================
# 2. Đường dẫn video
# ========================
video_path = r"D:\Vehicle-Couning-main\Vehicle-Couning-main\testing\Videodemxe\hld.mp4"
cap = cv2.VideoCapture(video_path)

# ========================
# 3. Tọa độ 2 line (4 điểm)
# ========================
START1 = sv.Point(233, 412)
END1   = sv.Point(528, 430)

START2 = sv.Point(633, 422)
END2   = sv.Point(905, 391)

# ========================
# 4. Bộ nhớ tracking
# ========================
track_history = defaultdict(lambda: [])
crossed_line1 = set()
crossed_line2 = set()

# ========================
# 5. Chuẩn bị ghi video output
# ========================
video_info = sv.VideoInfo.from_video_path(video_path)
output_dir = r"D:\Vehicle-Couning-main\Vehicle-Couning-main\testing\Outputvideo"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "output_two_lines.mp4")

with sv.VideoSink(output_path, video_info) as sink:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # ========================
        # 6. Tracking với YOLOv8
        # ========================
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

        # ========================
        # 7. Kiểm tra qua line1 & line2
        # ========================
        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            cx, cy = float(x), float(y)

            # --- line 1 ---
            if START1.x < cx < END1.x and abs(cy - START1.y) < 5:
                if track_id not in crossed_line1:
                    crossed_line1.add(track_id)

            # --- line 2 ---
            if START2.x < cx < END2.x and abs(cy - START2.y) < 5:
                if track_id not in crossed_line2:
                    crossed_line2.add(track_id)

        # ========================
        # 8. Vẽ line
        # ========================
        cv2.line(annotated_frame, (START1.x, START1.y), (END1.x, END1.y), (0, 255, 0), 2)
        cv2.line(annotated_frame, (START2.x, START2.y), (END2.x, END2.y), (0, 0, 255), 2)

        # Hiển thị tổng đếm
        count_text1 = f"Line 1 count: {len(crossed_line1)}"
        count_text2 = f"Line 2 count: {len(crossed_line2)}"
        cv2.putText(annotated_frame, count_text1, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, count_text2, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Hiển thị video
        try:
            cv2.imshow("Vehicle Counting", annotated_frame)
        except cv2.error:
            pass

        sink.write_frame(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Video đã lưu: {output_path}")
