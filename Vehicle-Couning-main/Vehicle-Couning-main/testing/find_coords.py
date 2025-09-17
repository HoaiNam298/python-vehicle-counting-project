import cv2
import tkinter as tk
from tkinter import messagebox

def find_line_coordinates(video_path, num_lines):
    points = []
    lines = []
    
    root = tk.Tk()
    root.withdraw()
    
    cv2.namedWindow("Video")
    
    def click_event(event, x, y, flags, param):
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print(f"Đã click: ({x},{y})")

            if len(points) == 2:
                lines.append((points[0], points[1]))
                print(f"✅ Đã lấy đủ 2 tọa độ cho line {len(lines)}")
                points.clear()
                if len(lines) == num_lines:
                    cv2.destroyAllWindows()
                    messagebox.showinfo("Thông báo", f"Đã lấy đủ {num_lines} line. Vui lòng đóng cửa sổ video và tiếp tục.")

    cv2.setMouseCallback("Video", click_event)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không thể mở video. Vui lòng kiểm tra đường dẫn!")
        return None
        
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        for l in lines:
            cv2.line(frame, l[0], l[1], (0, 255, 0), 2)
        for pt in points:
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)

        cv2.imshow("Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return lines