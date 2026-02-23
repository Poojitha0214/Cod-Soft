import cv2

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

img = cv2.imread("face.jpg")

if img is None:
    print("Image not found!")
    exit()

img = cv2.resize(img, None, fx=0.7, fy=0.7)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=6,
    minSize=(80, 80)
)

print("Number of faces detected:", len(faces))
# Keep only the largest face
if len(faces) > 0:
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    faces = [faces[0]]
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)

cv2.imshow("Face Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

