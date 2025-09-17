import cv2
import supervision as sv
from ultralytics import YOLO
import os
import tkinter as tk
from tkinter import messagebox

model = YOLO("yolov8n.pt")

def run_vehicle_counting(video_path, lines):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không thể mở video. Vui lòng kiểm tra đường dẫn!")
        return

    line_zones = []
    if len(lines) >= 1:
        line_zones.append(sv.LineZone(start=sv.Point(lines[0][0][0], lines[0][0][1]),
                                      end=sv.Point(lines[0][1][0], lines[0][1][1])))
    if len(lines) == 2:
        line_zones.append(sv.LineZone(start=sv.Point(lines[1][0][0], lines[1][0][1]),
                                      end=sv.Point(lines[1][1][0], lines[1][1][1])))

    video_info = sv.VideoInfo.from_video_path(video_path)
    output_dir = "Outputvideo"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"output_{len(lines)}_lines.mp4")

    with sv.VideoSink(output_path, video_info) as sink:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            results = model.track(
                frame,
                classes=[2, 3, 5, 7],
                persist=True,
                tracker="bytetrack.yaml",
                device="cpu"
            )
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            for i, line_zone in enumerate(line_zones):
                line_zone.trigger(detections)

            annotated_frame = results[0].plot()

            for i, line_zone in enumerate(line_zones):
                color = (0, 255, 0) if i == 0 else (0, 0, 255)
                
                # Sửa lỗi: Truy cập đúng tọa độ từ đối tượng sv.LineZone
                cv2.line(annotated_frame, (line_zone.start.x, line_zone.start.y),
                         (line_zone.end.x, line_zone.end.y), color, 2)
                
                count_text = f"Line {i+1}: {line_zone.in_count}"
                cv2.putText(annotated_frame, count_text, (10, 30 + i * 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            try:
                cv2.imshow("Vehicle Counting", annotated_frame)
            except cv2.error:
                pass

            sink.write_frame(annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Hoàn thành", f"✅ Video đã lưu: {output_path}")