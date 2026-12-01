# gesture-recognition

Hệ thống nhận diện cử chỉ bàn tay theo thời gian thực sử dụng MediaPipe Hands, chuẩn hóa tọa độ tương đối theo cổ tay (Wrist-Relative Normalization) và phân loại bằng Random Forest Classifier (scikit-learn).

# Cấu trúc repository

webcam.py: Script chạy nhận diện cử chỉ trực tiếp qua webcam bằng OpenCV, MediaPipe và mô hình đã huấn luyện.

rf_gesture_model_v2.pkl: Mô hình Random Forest đã được huấn luyện và lưu trữ.

meme/: Thư mục tài nguyên hỗ trợ minh họa/demo.

README.md: Tài liệu hướng dẫn cài đặt và sử dụng.

# Cài đặt thư viện

pip install opencv-python mediapipe numpy joblib scikit-learn


# Cách chạy

Đảm bảo webcam.py và rf_gesture_model_v2.pkl nằm cùng thư mục, sau đó chạy:

python webcam.py


Nhấn ESC để thoát chương trình.

# Lưu ý

Nếu máy tính có nhiều camera hoặc không nhận camera mặc định, đổi cv2.VideoCapture(0) thành 1 hoặc 2 trong webcam.py.
