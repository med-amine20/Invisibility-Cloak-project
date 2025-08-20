import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # essaie sans CAP_DSHOW si ça bloque

if not cap.isOpened():
    print("❌ Impossible d'ouvrir la caméra")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Impossible de lire une frame")
        break

    cv2.imshow("Test Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
