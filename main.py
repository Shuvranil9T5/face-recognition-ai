import cv2
import face_recognition
import pickle
import numpy as np
from deepface import DeepFace

# Load known face encodings
print("[INFO] Loading encodings...")

data = pickle.loads(open("encodings.pickle", "rb").read())

# Eye detector
eye_cascade = cv2.CascadeClassifier(
    "haarcascade_eye.xml"
)

# Webcam
video_capture = cv2.VideoCapture(0)

print("[INFO] Starting webcam...")

while True:

    ret, frame = video_capture.read()

    if not ret:
        break

    # Resize frame
    small_frame = cv2.resize(
        frame,
        (0, 0),
        fx=0.25,
        fy=0.25
    )

    rgb_small = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect faces
    boxes = face_recognition.face_locations(rgb_small)

    encodings = face_recognition.face_encodings(
        rgb_small,
        boxes
    )

    names = []

    # -----------------------------
    # FACE RECOGNITION
    # -----------------------------

    for encoding in encodings:

        matches = face_recognition.compare_faces(
            data["encodings"],
            encoding
        )

        name = "Unknown"

        face_distances = face_recognition.face_distance(
            data["encodings"],
            encoding
        )

        if len(face_distances) > 0:

            best_match_index = np.argmin(
                face_distances
            )

            if matches[best_match_index]:
                name = data["names"][
                    best_match_index
                ]

        names.append(name)

    # -----------------------------
    # DRAW RESULTS
    # -----------------------------

    for ((top, right, bottom, left), name) in zip(
        boxes,
        names
    ):

        # Scale back
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Face region
        face_region = frame[
            top:bottom,
            left:right
        ]

        emotion_text = "Unknown"
        gender_text = "Unknown"

        # -----------------------------
        # AI ANALYSIS
        # -----------------------------

        try:

            analysis = DeepFace.analyze(
                face_region,
                actions=['emotion', 'gender'],
                enforce_detection=False,
                silent=True
            )

            result = analysis[0]

            # Emotion
            emotion_text = result[
                'dominant_emotion'
            ].capitalize()

            # Gender
            gender_text = result[
                'dominant_gender'
            ]

        except:
            pass

        # -----------------------------
        # FACE BOX
        # -----------------------------

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Label
        label = (
            f"{name} | "
            f"{gender_text} | "
            f"{emotion_text}"
        )

        cv2.rectangle(
            frame,
            (left, bottom - 35),
            (right, bottom),
            (0, 255, 0),
            cv2.FILLED
        )

        cv2.putText(
            frame,
            label,
            (left + 6, bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2
        )

        # -----------------------------
        # EYE DETECTION
        # -----------------------------

        gray_face = cv2.cvtColor(
            face_region,
            cv2.COLOR_BGR2GRAY
        )

        eyes = eye_cascade.detectMultiScale(
            gray_face,
            scaleFactor=1.1,
            minNeighbors=5
        )

        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                face_region,
                (ex, ey),
                (ex + ew, ey + eh),
                (255, 0, 0),
                2
            )

    # Show frame
    cv2.imshow(
        "AI Face Recognition System",
        frame
    )

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()