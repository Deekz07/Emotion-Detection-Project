import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('model/emotion_model.h5')

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Load face detector
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        roi_gray = gray[y:y+h, x:x+w]

        roi_gray = cv2.resize(roi_gray, (48,48))

        roi = roi_gray.astype('float') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)

        max_index = int(np.argmax(prediction))

        emotion = emotion_labels[max_index]

        confidence = int(np.max(prediction) * 100)

        label = f'{emotion} ({confidence}%)'

        # Emotion-based colors
        if emotion == 'Happy':
            color = (0,255,0)

        elif emotion == 'Angry':
            color = (0,0,255)

        elif emotion == 'Sad':
            color = (255,0,0)

        elif emotion == 'Surprise':
            color = (0,255,255)

        else:
            color = (255,255,255)

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.imshow('Emotion Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()