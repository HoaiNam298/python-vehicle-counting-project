import tkinter as tk
from tkinter import filedialog, messagebox
import sys
import os
import cv2
from collections import defaultdict
import supervision as sv
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from find_coords import find_line_coordinates

# ========================
# Load YOLOv8 model 1 lần
# ========================
model = YOLO("yolov8n.pt")  # model nhẹ

# Biến toàn cục
video_path = None
lines = []

def select_video():
    global video_path
    file_path = filedialog.askopenfilename(
        title="Chọn video",
        filetypes=[("Video files", "*.mp4")]
    )
    if file_path:
        video_path = file_path
        video_path_entry.delete(0, tk.END)
        video_path_entry.insert(0, file_path)

def update_line_entries():
    if line_choice.get() == 1:
        frame_line2.grid_remove()
    else:
        frame_line2.grid(row=3, column=0, columnspan=3, sticky="w")

def find_coords():
    global lines, video_path
    num_lines = line_choice.get()

    if not video_path:
        messagebox.showerror("Lỗi", "Vui lòng chọn video trước!")
        return

    lines = find_line_coordinates(video_path, num_lines)

    if lines:
        entry_start1.delete(0, tk.END)
        entry_end1.delete(0, tk.END)
        entry_start2.delete(0, tk.END)
        entry_end2.delete(0, tk.END)

        if len(lines) >= 1:
            entry_start1.insert(0, f"{lines[0][0][0]},{lines[0][0][1]}")
            entry_end1.insert(0, f"{lines[0][1][0]},{lines[0][1][1]}")

        if len(lines) == 2:
            entry_start2.insert(0, f"{lines[1][0][0]},{lines[1][0][1]}")
            entry_end2.insert(0, f"{lines[1][1][0]},{lines[1][1][1]}")

def run_vehicle_counting(video_path, lines):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", f"Không mở được video: {video_path}")
        return

    crossed_lines = [set() for _ in range(len(lines))]

    video_info = sv.VideoInfo.from_video_path(video_path)
    output_dir = os.path.join(os.path.dirname(video_path), "Outputvideo")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "output_counting.mp4")

    with sv.VideoSink(output_path, video_info) as sink:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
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

            # Kiểm tra qua line
            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                cx, cy = float(x), float(y)

                for idx, line in enumerate(lines):
                    (x1, y1), (x2, y2) = line
                    if min(x1, x2) <= cx <= max(x1, x2) and abs(cy - y1) < 5:
                        if track_id not in crossed_lines[idx]:
                            crossed_lines[idx].add(track_id)

            # Vẽ line + text count
            for idx, line in enumerate(lines):
                (x1, y1), (x2, y2) = line
                color = (0, 255, 0) if idx == 0 else (0, 0, 255)
                cv2.line(annotated_frame, (x1, y1), (x2, y2), color, 2)
                count_text = f"Line {idx+1} count: {len(crossed_lines[idx])}"
                cv2.putText(annotated_frame, count_text, (10, 30 + idx*40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            cv2.imshow("Vehicle Counting", annotated_frame)
            sink.write_frame(annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Hoàn thành", f"✅ Video đã lưu: {output_path}")

def start_counting():
    if not video_path:
        messagebox.showerror("Lỗi", "Chưa chọn video!")
        return
    if not lines:
        messagebox.showerror("Lỗi", "Chưa chọn tọa độ line!")
        return

    run_vehicle_counting(video_path, lines)

# ========================
# GUI
# ========================
root = tk.Tk()
root.title("Ứng dụng đếm xe nhóm 6")

main_frame = tk.Frame(root, padx=10, pady=10)
main_frame.pack()

tk.Label(main_frame, text="Đường dẫn Video:", font=("Arial", 12)).grid(row=0, column=0, sticky="w", pady=5)
video_path_entry = tk.Entry(main_frame, width=50)
video_path_entry.grid(row=0, column=1, pady=5)
tk.Button(main_frame, text="Chọn Video", command=select_video).grid(row=0, column=2, padx=5, pady=5)

line_choice = tk.IntVar(value=1)
tk.Label(main_frame, text="Số Line:", font=("Arial", 12)).grid(row=1, column=0, sticky="w", pady=5)
tk.Radiobutton(main_frame, text="1 Line", variable=line_choice, value=1, command=update_line_entries).grid(row=1, column=1, sticky="w")
tk.Radiobutton(main_frame, text="2 Lines", variable=line_choice, value=2, command=update_line_entries).grid(row=1, column=1, sticky="e")

frame_line1 = tk.Frame(main_frame)
frame_line1.grid(row=2, column=0, columnspan=3, sticky="w")
tk.Label(frame_line1, text="Tọa độ Line 1 (x,y):", font=("Arial", 12)).pack(side="left")
entry_start1 = tk.Entry(frame_line1, width=15)
entry_start1.pack(side="left", padx=5)
tk.Label(frame_line1, text="-").pack(side="left")
entry_end1 = tk.Entry(frame_line1, width=15)
entry_end1.pack(side="left")

frame_line2 = tk.Frame(main_frame)
tk.Label(frame_line2, text="Tọa độ Line 2 (x,y):", font=("Arial", 12)).pack(side="left")
entry_start2 = tk.Entry(frame_line2, width=15)
entry_start2.pack(side="left", padx=5)
tk.Label(frame_line2, text="-").pack(side="left")
entry_end2 = tk.Entry(frame_line2, width=15)
entry_end2.pack(side="left")

button_frame = tk.Frame(main_frame)
button_frame.grid(row=4, column=0, columnspan=3, pady=10)
tk.Button(button_frame, text="Tìm Tọa Độ", command=find_coords, font=("Arial", 12)).pack(side="left", padx=10)
tk.Button(button_frame, text="Bắt Đầu Đếm Xe", command=start_counting, font=("Arial", 12)).pack(side="left", padx=10)

update_line_entries()
root.mainloop()
