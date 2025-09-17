import cv2
from collections import defaultdict
import supervision as sv
from ultralytics import YOLO

# ========================
# 1. Load YOLOv8 model
# ========================
model = YOLO("yolov8n.pt")  # model nhẹ

# ========================
# 2. Đường dẫn video (đổi tuỳ ý)
# ========================
video_path = r"D:\Vehicle-Couning-main\Vehicle-Couning-main\testing\demxect.mp4"
cap = cv2.VideoCapture(video_path)

# Lấy kích thước video
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ========================
# 3. Tọa độ đường đếm (tỉ lệ để dùng cho mọi video)
# ========================
START = sv.Point(int(video_width * 0.3), int(video_height * 0.5))
END   = sv.Point(int(video_width * 0.7), int(video_height * 0.5))

# ========================
# 4. Lưu lịch sử track
# ========================
track_history = defaultdict(lambda: [])
crossed_objects = {}

# ========================
# 5. Chuẩn bị ghi video output
# ========================
video_info = sv.VideoInfo.from_video_path(video_path)
sink = sv.VideoSink("output_single_line.mp4", video_info)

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

    detections = sv.Detections.from_ultralytics(results[0])
    boxes = results[0].boxes.xywh.cpu()
    track_ids = results[0].boxes.id.int().cpu().tolist() if results[0].boxes.id is not None else []

    annotated_frame = results[0].plot()

    # ========================
    # 7. Kiểm tra băng qua line
    # ========================
    for box, track_id in zip(boxes, track_ids):
        x, y, w, h = box
        track = track_history[track_id]
        track.append((float(x), float(y)))
        if len(track) > 30:
            track.pop(0)

        if START.x < x < END.x and abs(y - START.y) < 5:
            if track_id not in crossed_objects:
                crossed_objects[track_id] = True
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
    cv2.putText(annotated_frame, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # ========================
    # 8. Hiển thị video live
    # ========================
    cv2.imshow("Vehicle Counting", annotated_frame)

    # Lưu video
    sink.write_frame(annotated_frame)

    # Thoát khi bấm Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ========================
# 9. Giải phóng tài nguyên
# ========================
cap.release()
sink.release()
cv2.destroyAllWindows()
