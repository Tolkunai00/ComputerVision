from datetime import datetime
import cv2
import numpy as np

img = np.zeros((500, 500, 3))

cap = cv2.VideoCapture(0)

if cap.isOpened():
    print('Камера жок экен')

while True:
    ret, image = cap.read()
    if not ret:
        print('Кадр жок экен')

    format_date = datetime.now().strftime('%d.%m.%Y')

    cv2.putText(image, 'II20 Tolkunai', (220, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (155, 255, 50), 2)

    cv2.putText(image, f'Time {format_date}', (250, 100), cv2.FONT_HERSHEY_SIMPLEX,
                1, (155, 255, 50), 2)

    cv2.imshow('Видео', image)

    if  cv2.waitKey(1) & 0xff == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()