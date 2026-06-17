import tempfile
import cv2
import numpy as np
from ultralytics import YOLO
import streamlit as st
import time

st.title('Yolo + Streamlit +OpenCV')

st.sidebar.header('Меню')
model_name = st.sidebar.selectbox('Выберите модель Yolo', ['yolov8n.pt', 'yolov11n.pt'])
conf_value = st.sidebar.slider('Точность', 0.10, 0.95, 0.5, 0.05)
type_button = st.sidebar.radio('Режим работы: ', ['Фото', 'Видео', 'Камера'])
start_button = st.sidebar.button('Запустить')

model = YOLO(model_name)
all_classes = list(model.names.values())

select_class = st.sidebar.multiselect('Выберите классы для детекции', all_classes,
                                      default=['person', 'airplane'])
st.sidebar.info(f'Выбрано классов: {len(select_class)}')

def check_frame(frame):
    result = model(frame, stream=True, conf=conf_value, verbose=False)
    counts = {}

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf[0]), 2)
            counts[label] = counts.get(label, 0) + 1

            if label not in select_class:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame,f'{label}, {conf*100}%', (x, y -10),
                        cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 0, 0), 2)
        return frame, counts

if type_button == 'Фото':
    image_file = st.file_uploader('Загружите фото', type=['jpg', 'jpeg', 'png'])
    if image_file and type_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_class, counts = check_frame(frame)
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption='Результат Yolo model', use_container_width=True)
        st.write(f'Обноружено обьектов : {sum(counts.values())}')
        st.json(counts)

elif type_button == 'Видео':
    video_file = st.file_uploader('Загружите видео', type=['mp4'])
    if video_file and type_button:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(temp_file.name)

        check_video = st.empty()
        total_counts = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_class, counts = check_frame(frame)
            frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
            check_video.image(frame_rgb)
        for k, v in counts.items():
            total_counts[k] = total_counts.get(k, 0) + v
        cap.release()
        st.write(f'Всего обьектов найдено : {sum(total_counts, cv2.COLOR_BGR2RGB)}')
        st.json(total_counts)

elif type_button == 'Камера' and start_button:
    cap = cv2.VideoCapture(0)
    start_fps = 0
    info_video = st.empty()
    check_video = st.empty()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Camera not found')
            break
        frame_class, counts = check_frame(frame)
        end_time = time.time()
        fps = 1 / (end_time - start_fps) if start_fps != 0 else 0
        start_fps = end_time

        cv2.putText(frame, f'FPS {round(fps)}', (0, 50),
        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0 ), 2)
        st.write(f'Обноружено обьектов : {sum(counts.values())}')
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        check_video.image(frame_rgb)

        info_video.markdown(
        f"""FPS: {fps:.2f},
        Объект: {sum(counts.values())},
        Классы: {','.join([f'{k}: {v}' for k, v in counts.items()])}"""
        )
    cap.release()
    cv2.destroyAllWindows()

else:
    st.info('Выберите режим классы и нажмите запустить')



