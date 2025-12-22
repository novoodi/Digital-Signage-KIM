import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from collections import deque
import time

# --- [설정값] ---
MODEL_PATH = 'kiosk_vad_model_v2_aug.h5'  # 방금 저장된 모델 파일 이름
SEQUENCE_LENGTH = 90   # 모델이 학습한 프레임 수
IMG_WIDTH = 100        # 모델 입력 너비
IMG_HEIGHT = 50        # 모델 입력 높이
THRESHOLD = 0.5        # 말함/안말함 기준 (0.5 이상이면 말함)

# --- [모델 로드] ---
print(">>> 모델 로딩 중... 잠시만 기다려주세요.")
model = load_model(MODEL_PATH)
print(">>> 모델 로딩 완료!")

# --- [실시간 예측 함수] ---
def run_inference():
    # 웹캠 켜기 (0번은 기본 카메라)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("에러: 웹캠을 열 수 없습니다.")
        return

    # 프레임을 저장할 큐(Queue) 생성 (최대 90개까지만 저장하고 오래된 건 버림)
    frames_queue = deque(maxlen=SEQUENCE_LENGTH)
    
    # 초당 프레임 수(FPS) 계산용
    prev_time = 0
    
    status_text = "Buffering..." # 현재 상태 텍스트
    color = (0, 255, 255)        # 텍스트 색상 (초기: 노랑)

    print(">>> 실행 중... 'q'를 누르면 종료됩니다.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. 이미지 전처리 (학습할 때와 똑같이 해줘야 함)
        resized_frame = cv2.resize(frame, (IMG_WIDTH, IMG_HEIGHT))
        normalized_frame = resized_frame / 255.0
        
        # 큐에 프레임 추가
        frames_queue.append(normalized_frame)

        # 2. 데이터가 90개(3초 분량) 쌓였을 때부터 예측 시작
        if len(frames_queue) == SEQUENCE_LENGTH:
            # 모델 입력 형태에 맞게 차원 변경: (1, 90, 50, 100, 3)
            input_data = np.expand_dims(list(frames_queue), axis=0)
            
            # 예측 수행
            prediction = model.predict(input_data, verbose=0)[0][0]
            
            # 결과 해석
            if prediction > THRESHOLD:
                status_text = f"SPEAKING ({prediction*100:.1f}%)"
                color = (0, 0, 255) # 빨간색 (말함)
            else:
                status_text = f"Silent ({prediction*100:.1f}%)"
                color = (0, 255, 0) # 초록색 (조용함)

        # 3. 화면에 결과 표시
        # 원본 화면에 상태 텍스트 출력
        cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # 데이터가 부족하면 버퍼링 표시
        if len(frames_queue) < SEQUENCE_LENGTH:
            loading_text = f"Loading... {len(frames_queue)}/{SEQUENCE_LENGTH}"
            cv2.putText(frame, loading_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # FPS 표시
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 화면 출력
        cv2.imshow('Kiosk VAD Test', frame)

        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()