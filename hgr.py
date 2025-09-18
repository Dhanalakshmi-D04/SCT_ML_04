import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('gesture_model.h5')
gesture_labels = ['fist', 'okay', 'palm', 'peace']  
img_size = 64

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(gray, (img_size, img_size))
    roi = roi.astype('float32') / 255.0
    roi = roi.reshape(1, img_size, img_size, 1)
    return roi

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    #
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi_frame = frame[y1:y2, x1:x2]
    input_image = preprocess(roi_frame)

    pred = model.predict(input_image)[0]
    label_index = np.argmax(pred)
    confidence = pred[label_index]
    label = gesture_labels[label_index]

    #
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f'{label} ({confidence:.2f})', (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
