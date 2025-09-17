import cv2
from collections import defaultdict
import supervision as sv
from ultralytics import YOLO

# ========================
# 1. Load YOLOv8 model
# ========================
model = YOLO("yolov8n.pt")  # model nhẹ

# ========================
# 2. Đường dẫn video
# ========================
video_path = r"D:\Vehicle-Couning-main\Vehicle-Couning-main\testing\hld.mp4"
cap = cv2.VideoCapture(video_path)

# ========================
# 3. Tọa độ đường đếm (line ngang)
# ========================
START = sv.Point(625, 417)
END   = sv.Point(924, 392)

# ========================
# 4. Lưu lịch sử track
# ========================
track_history = defaultdict(lambda: [])
crossed_objects = {}

# ========================
# 5. Chuẩn bị ghi video output
# ========================
video_info = sv.VideoInfo.from_video_path(video_path)
with sv.VideoSink("output_single_line.mp4", video_info) as sink:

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

        # Lấy detections từ YOLOv8 -> supervision
        detections = sv.Detections.from_ultralytics(results[0])

        # Lấy box và track ID
        boxes = results[0].boxes.xywh.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist() if results[0].boxes.id is not None else []

        # Annotated frame
        annotated_frame = results[0].plot()

        # ========================
        # 7. Kiểm tra băng qua line (line ngang)
        # ========================
        line_y = START.y
        line_thickness = 10  # ±10px vùng "băng qua line"

        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            track = track_history[track_id]
            track.append((float(x), float(y)))
            if len(track) > 30:
                track.pop(0)

            # Kiểm tra xe băng qua line
            if (line_y - line_thickness) < y < (line_y + line_thickness):
                if track_id not in crossed_objects:
                    crossed_objects[track_id] = True
                    print(f"🚗 Object {track_id} crossed at y={y}")  # debug

                # Vẽ rectangle cho xe đã băng qua line
                cv2.rectangle(
                    annotated_frame,
                    (int(x - w / 2), int(y - h / 2)),
                    (int(x + w / 2), int(y + h / 2)),
                    (0, 255, 0),
                    2
                )

        # Vẽ line đếm xe
        cv2.line(annotated_frame, (START.x, START.y), (END.x, END.y), (0, 255, 0), 2)

        # Hiển thị số lượng
        count_text = f"Objects crossed: {len(crossed_objects)}"
        cv2.putText(annotated_frame, count_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Hiển thị video live (nếu môi trường hỗ trợ GUI)
        try:
            cv2.imshow("Vehicle Counting", annotated_frame)
        except cv2.error:
            pass

        # Lưu video
        sink.write_frame(annotated_frame)

        # Nhấn Q để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print("✅ Video đã lưu: output_single_line.mp4")
