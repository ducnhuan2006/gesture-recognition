## 📊 Dataset
Dữ liệu huấn luyện cho mô hình nhận diện cử chỉ được lưu trữ trên Hugging Face:
- **Link Dataset:** https://huggingface.co/datasets/ducnhuan/ASL
- **Link Dataset:** https://huggingface.co/datasets/ducnhuan/ASL-mobile

# gesture-recognition

Hệ thống nhận diện cử chỉ bàn tay theo thời gian thực sử dụng MediaPipe Hands, chuẩn hóa tọa độ tương đối theo cổ tay (Wrist-Relative Normalization) và phân loại bằng Random Forest Classifier (scikit-learn).

## Yêu cầu hệ thống

- **Python 3.11.9** (bắt buộc)

  > `mediapipe==0.10.9` chỉ phát hành wheel cho Python 3.11 trở xuống. Trên Python 3.12+ sẽ gặp lỗi `No matching distribution found for mediapipe==0.10.9`.

- Webcam (USB hoặc tích hợp)
- Hệ điều hành: Windows / Linux / macOS

## Cấu trúc repository

- `webcam.py`: Script chạy nhận diện cử chỉ trực tiếp qua webcam bằng OpenCV, MediaPipe và mô hình đã huấn luyện.
- `rf_gesture_model_v3.pkl`: Mô hình Random Forest đã được huấn luyện và lưu trữ.
- `requirements.txt`: Danh sách thư viện với phiên bản cố định.
- `meme/`: Thư mục tài nguyên hỗ trợ minh họa/demo.
- `README.md`: Tài liệu hướng dẫn cài đặt và sử dụng.

## Cài đặt

### 1. Tạo môi trường ảo với Python 3.11

**Windows (CMD):**

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Cài thư viện

```bash
pip install -r requirements.txt
```

Hoặc cài thủ công:

```bash
pip install opencv-python==5.1.0.95 numpy==2.4.6 joblib==1.6.0 mediapipe==0.10.18 scikit-learn==1.9.1
```

## Cách chạy

Đảm bảo `webcam.py`, `rf_gesture_model_v3.pkl` và thư mục `meme/` nằm cùng thư mục, sau đó chạy:

```bash
python webcam.py
```

Nhấn `ESC` để thoát chương trình.

## Lưu ý

- Nếu máy tính có nhiều camera hoặc không nhận camera mặc định, đổi `cv2.VideoCapture(0)` thành `1` hoặc `2` trong `webcam.py`.
- Khi phát hiện cử chỉ `peace` với độ tin cậy > 70%, chương trình tự động lưu ảnh vào thư mục `photos/`
