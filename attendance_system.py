import cv2
import os
import csv
import numpy as np
import pandas as pd
from datetime import datetime

# ===============================
# ATTENDANCE CONFIG
# ===============================
attendance_file = "attendance.xlsx"
marked_names = set()

font = cv2.FONT_HERSHEY_SIMPLEX

# ===============================
# ATTENDANCE FUNCTION
# ===============================
def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%d-%m-%Y")
    time = now.strftime("%H:%M:%S")

    # Create Excel file if not exists
    if not os.path.exists(attendance_file):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_excel(attendance_file, index=False)

    # Read existing attendance
    df = pd.read_excel(attendance_file)

    # Prevent duplicate entry
    if not df[(df["Name"] == name) & (df["Date"] == date)].empty:
        return False

    # Add new attendance row
    new_row = {"Name": name, "Date": date, "Time": time}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # Save back to Excel
    df.to_excel(attendance_file, index=False)

    return True



# ===============================
# LOAD DATASET & TRAIN MODEL
# ===============================
data_path = "dataset"

faces = []
labels = []
label_map = {}
current_label = 0

for person_name in os.listdir(data_path):
    person_path = os.path.join(data_path, person_name)

    if not os.path.isdir(person_path):
        continue

    label_map[current_label] = person_name

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(current_label)

    current_label += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

# ===============================
# FACE DETECTOR
# ===============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ===============================
# CAMERA
# ===============================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected_faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in detected_faces:
        face_roi = gray[y:y+h, x:x+w]

        # Resize for better LBPH consistency
        face_roi = cv2.resize(face_roi, (200, 200))

        label, confidence = recognizer.predict(face_roi)

        # Recognition decision
        if confidence < 90:
            name = label_map[label]

            cv2.putText(frame, name, (x, y - 10),
                        font, 1, (0, 255, 0), 2)

            # Mark attendance only once per person
            if name not in marked_names:
                result = mark_attendance(name)
                if result:
                    marked_names.add(name)

            if name in marked_names:
                cv2.putText(frame, "Attendance Marked", (20, 40),
                            font, 1, (0, 255, 255), 2)
        else:
            name = "Unknown"
            cv2.putText(frame, name, (x, y - 10),
                        font, 1, (0, 0, 255), 2)

        # Show confidence value (for debugging)
        cv2.putText(frame, f"Conf: {confidence:.2f}",
                    (x, y + h + 25),
                    font, 0.7, (255, 255, 0), 2)

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (0, 255, 0), 2)

    cv2.imshow("Face Attendance System", frame)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()



