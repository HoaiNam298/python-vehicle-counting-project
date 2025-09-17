import cv2
import tkinter as tk
from tkinter import messagebox

video_path = r"D:\Vehicle-Couning-main\Vehicle-Couning-main\testing\Videodemxe\hld.mp4"
cap = cv2.VideoCapture(video_path)

points = []  # Lưu các điểm hiện tại
lines = []   # Lưu các line

# Khởi tạo tkinter ẩn để dùng messagebox
root = tk.Tk()
root.withdraw()  # ẩn cửa sổ chính

ask_line2 = False  # Biến để kiểm tra đã hỏi lấy line 2 chưa

def click_event(event, x, y, flags, param):
    global points, lines, ask_line2
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Đã click: {x},{y}")

        if len(points) == 2:
            lines.append((points[0], points[1]))
            print(f"✅ Đã lấy đủ 2 tọa độ line {len(lines)}")
            points.clear()  # Reset để vẽ line tiếp theo

            if len(lines) == 1 and not ask_line2:
                # Hỏi popup có muốn lấy line 2
                ask_line2 = True
                answer = messagebox.askyesno("Xác nhận", "Bạn có muốn lấy tọa độ line thứ 2 không?")
                if not answer:
                    cap.release()
                    cv2.destroyAllWindows()
                    print("✅ Kết thúc. Các line đã lấy:")
                    for idx, l in enumerate(lines):
                        print(f"Line {idx+1}: {l[0]} -> {l[1]}")
                    exit()
            elif len(lines) == 2:
                # Nếu đủ 2 line, thoát luôn
                cap.release()
                cv2.destroyAllWindows()
                print("✅ Đã lấy đủ 2 line. Kết thúc.")
                for idx, l in enumerate(lines):
                    print(f"Line {idx+1}: {l[0]} -> {l[1]}")
                exit()

cv2.namedWindow("Video")
cv2.setMouseCallback("Video", click_event)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Vẽ các line đã chọn
    for l in lines:
        cv2.line(frame, l[0], l[1], (0, 255, 0), 2)
    # Vẽ các điểm đang click
    for pt in points:
        cv2.circle(frame, pt, 5, (0, 0, 255), -1)

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Nhấn Q để thoát thủ công
        break

cap.release()
cv2.destroyAllWindows()
