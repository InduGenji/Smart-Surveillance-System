import os
import cv2
import face_recognition
import numpy as np
from datetime import datetime
import winsound
import time

# ================= CONFIG =================
DATASET_PATH = "dataset"   # folder inside project
FACE_DISTANCE_THRESHOLD = 0.5
UNKNOWN_FACE_THRESHOLD = 5  # seconds
ALERT_SOUND = "alert.wav"
ALERTS_DIR = "alerts"

# ==========================================


def encode_faces(dataset_path):
    known_face_encodings = []
    known_face_names = []

    print("[INFO] Encoding faces...")

    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)
        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(person_path, img_name)
                image = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image)

                for enc in encodings:
                    known_face_encodings.append(enc)
                    known_face_names.append(person)
                    print(f"[ENCODED] {person} - {img_name}")

    return known_face_encodings, known_face_names


def play_alert():
    try:
        winsound.PlaySound(ALERT_SOUND, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
        print("[ERROR] Alarm failed:", e)

def save_unknown(frame, location):
    if not os.path.exists(ALERTS_DIR):
        os.makedirs(ALERTS_DIR)

    top, right, bottom, left = location
    face = frame[top:bottom, left:right]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"unknown_{timestamp}.jpg"
    filepath = os.path.join(ALERTS_DIR, filename)

    cv2.imwrite(filepath, face)
    print(f"[ALERT] Unknown face saved -> {filepath}")



def run_surveillance(known_encodings, known_names):
    cap = cv2.VideoCapture(0)
    unknown_start = None
    alerted = False

    print("[INFO] Camera started")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        for encoding, location in zip(encodings, locations):
            distances = face_recognition.face_distance(known_encodings, encoding)
            name = "Unknown"

            if len(distances) > 0:
                best = np.argmin(distances)
                if distances[best] < FACE_DISTANCE_THRESHOLD:
                    name = known_names[best]
            current_time = time.time()

            if name == "Unknown":
                if unknown_start is None:
                    unknown_start = current_time

                elapsed = current_time - unknown_start

                if elapsed >= UNKNOWN_FACE_THRESHOLD and not alerted:
                    print("[ALERT] Unknown face confirmed")

                    play_alert()
                    save_unknown(frame, location)

                    alerted = True

            else:
                unknown_start = None
                alerted = False


            top, right, bottom, left = location
            color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Smart Surveillance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if not os.path.exists(DATASET_PATH):
        print("[ERROR] Dataset folder not found")
        exit()

    encodings, names = encode_faces(DATASET_PATH)
    run_surveillance(encodings, names)
