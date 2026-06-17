import cv2
from ultralytics import YOLO
import time
import streamlit as st

from all_opencv import count_person

st.title('OpenCV + Yolov8 + Streamlit')

st.sidebar.header('Настройки')
model_name = st.sidebar.selectbox('Выберите модел: ', ['yolov8n', 'yolo11n.pt'])
st.sidebar.slider('Минимальная точность: ', 0.25, 0.9, 0.5, 0.05)
start_button = st.sidebar.button('Запустить')

model = YOLO(model_name)

print_image = st.image([])

if start_button:
    st.success('Модел загружена')
    cap = cv2.VideoCapture(0)
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error('Камера не работает')
            break

        result = model(frame, stream=True, conf=count_person)

        for i in result:
            for n in i.boxes:
                cls = int(n.cls[0])
                label = model.name[cls]
                conf = round(float(n.conf[0]), 2)

                x, y, w, h = map(int, n.xyxy[0])
                cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
                cv2.putText(frame, f'{label}, {conf * 100}%', (x, y-10),
                            cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), 2)

        end_time = time.time()
        fps = 1 / (end_time - start_time)
        cv2.putText(frame, f'FPS: {fps}', (10, 30),
                        cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 0, 0), 2)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        print_image.image(rgb_frame)

    cap.release()
    st.info('Видео остоновлен')
else:
     st.info('Нажмите кнопку чтобы запустить YOLO')