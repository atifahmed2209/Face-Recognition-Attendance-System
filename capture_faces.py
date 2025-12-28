import cv2
import os

# ===============================
# USER DETAILS
# ===============================
person_name = input("Enter person name: ").strip()
save_path = os.path.join("dataset", person_name)

# Create folder if not exists
if not os.path.exists(save_path):
    os.makedirs(save_path)

# ===============================
# CAMERA & FACE DETECTOR
# ===============================
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0
max_images = 40  # recommended

print("INFO: Look at the camera. Press 'q' to quit early.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        file_name = f"{count+1}.jpg"
        file_path = os.path.join(save_path, file_name)

        cv2.imwrite(file_path, face)
        count += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h),
                      (0, 255, 0), 2)

        cv2.putText(frame, f"Images: {count}/{max_images}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 255), 2)

        if count >= max_images:
            break

    cv2.imshow("Capturing Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"SUCCESS: {count} images saved in {save_path}")
