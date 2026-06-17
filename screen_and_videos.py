import time
import cv2
import os
from datetime import datetime
from ultralytics import YOLO

yolo_model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

path_screen = 'screens'
path_video = 'video'
os.makedirs(path_screen, exist_ok=True)
os.makedirs(path_video, exist_ok=True)

video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = int(cap.get(cv2.CAP_PROP_FPS))

if video_fps == 0:
    video_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
form_datetime = datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
form_video = f'{path_video}/video_{form_datetime}.mp4'
out = cv2.VideoWriter(form_video, fourcc, video_fps, (video_width, video_height))

counter_screen = 0

if not cap.isOpened():
    print('Camera is not opened')
    exit()

start_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print('Camera is empty')
        break

    count_person = 0
    classes = ['person']

    predict = yolo_model(frame, stream=True)
    for i in predict:
        for n in i.boxes:
            cls = int(n.cls[0])
            conf = float(n.conf[0])
            label = yolo_model.names[cls]

            if label == 'person':
                count_person += 1

            new_conf = round(100 * conf)

            if label in classes:
                x, y, w, h = map(int, n.xyxy[0])
                cv2.rectangle(frame, (x, y), (w, h), (0, 255, 255), 2)
                cv2.putText(frame, f'{label}:{new_conf}', (x, y -10),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 1)


        end_time = time.time()
        fps = 1.0 / (end_time - start_time)
        start_time = end_time
        cv2.putText(frame, f'FPS:{round(fps)}', (0, 50),
        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f'person: {count_person}', (0, 80),
                cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)


    cv2.imshow('Frame', frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('s'):
        form_screen = f'{path_screen}/screen_{counter_screen}.png'
        cv2.imwrite(form_screen, frame)
        counter_screen += 1


cap.release()
cv2.destroyAllWindows()