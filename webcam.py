import cv2, numpy as np, joblib
import mediapipe, tkinter, time, os

photo_mode = True
os.makedirs("photos", exist_ok=True)


fist = cv2.imread("meme/fist.jpg")
one = cv2.imread("meme/one.jpg")
peace = cv2.imread("meme/peace.jpg")
three = cv2.imread("meme/three.png")
four = cv2.imread("meme/four.png")
palm = cv2.imread("meme/palm.png")
ok = cv2.imread("meme/ok.png")
like = cv2.imread("meme/like.png")
dislike = cv2.imread("meme/dislike.png")
ily = cv2.imread("meme/ily.jpg")
meme_dict = {
        "fist": fist,
        "one": one,
        "peace": peace,
        "three": three,
        "four": four,
        "palm": palm,
        "ok": ok,
        "like": like,
        "dislike": dislike,
        "ily": ily
    }
size = 300
for key in meme_dict:
    meme_dict[key] = cv2.resize(meme_dict[key], (size, size))  # Resize meme images to a fixed size for display

def show_meme(prediction, confidence, frame, fps):
    cv2.putText(frame, f"{prediction} ({confidence:.1f}%)  FPS: {fps:.1f}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    frame[0:size, width-size:width] = meme_dict[prediction]



def normalize_landmarks(hand_landmarks):
    #đọc tọa độ các điểm landmark của bàn tay
    Landmarks = []
    for lm in hand_landmarks.landmark:
        Landmarks.append([lm.x, lm.y, lm.z])

    # Chuẩn hóa tọa độ các điểm landmark theo vị trí của cổ tay 
    wrist_x, wrist_y, wrist_z = Landmarks[0]
    for i in range(len(Landmarks)):
        Landmarks[i][0] -= wrist_x
        Landmarks[i][1] -= wrist_y
        Landmarks[i][2] -= wrist_z
    # Chuẩn hóa tọa độ các điểm landmark theo khoảng cách từ cổ tay đến các điểm khác
    max_value = 0
    for i in range(len(Landmarks)):
        max_value = max(max_value,abs(Landmarks[i][0]), abs(Landmarks[i][1]), abs(Landmarks[i][2]))
    for i in range(len(Landmarks)):
        if max_value != 0:
            Landmarks[i][0] /= max_value
            Landmarks[i][1] /= max_value
            Landmarks[i][2] /= max_value

    return np.array(Landmarks).flatten() # Trả về mảng 1 chiều chứa tất cả các tọa độ đã chuẩn hóa

model = joblib.load('rf_gesture_model_v3.pkl')
width = tkinter.Tk().winfo_screenwidth()*6//10
height = tkinter.Tk().winfo_screenheight()*7//10
mp_hands = mediapipe.solutions.hands
mp_drawing = mediapipe.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,      # Tắt chế độ ảnh tĩnh để tối ưu tốc độ FPS
    max_num_hands=1,              # Chỉ nhận diện 1 bàn tay chính
    min_detection_confidence=0.5, # Độ tự tin tối thiểu để nhận ra bàn tay
    min_tracking_confidence=0.5   # Độ tự tin để bám theo tay ở các khung hình tiếp theo
)

# Khởi tạo webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
cap.set(cv2.CAP_PROP_FPS, 30)  # Có thể thử 60 nếu webcam hỗ trợ
prev_time = time.time()
last_capture_time = 0.0
while True:
    curr_time = time.time()
    dt = curr_time - prev_time
    prev_time = curr_time
    fps = (1.0 / dt) if dt > 0 else 0.0
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    clean_frame = frame.copy()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    frame = cv2.resize(frame, (width, height))  # Đặt kích thước khung hình cố định để tăng tốc độ xử lý

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            features = normalize_landmarks(hand_landmarks).reshape(1, -1)
            probabilities = model.predict_proba(features)[0]
            class_index = np.argmax(probabilities)
            prediction = model.classes_[class_index]
            confidence = probabilities[class_index] * 100
            
            show_meme(prediction, confidence, frame, fps)
            if (photo_mode and prediction == "peace" and confidence > 70 and (time.time() - last_capture_time) >= 1):
                cv2.imwrite(f"photos/peace_{time.time_ns()}.jpg", clean_frame)
                last_capture_time = time.time()


                cv2.rectangle(frame, (10, 10), (width - 10, height - 10), (0, 255, 255), 6)
                cv2.putText(frame,"CHEESE! SAVED",(30, 100),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0, 255, 255),3,)
                cv2.imshow("Webcam", frame)
                cv2.waitKey(250)
            #cv2.rectangle(frame, (10, 10), (350, 60), (0, 0, 0), -1)
            #cv2.putText(frame, f"{prediction} ({confidence:.1f}%)", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Webcam', frame)
    if cv2.waitKey(1) == 27:  # Nhấn phím ESC để thoát
        break
cap.release()
hands.close()
cv2.destroyAllWindows()
