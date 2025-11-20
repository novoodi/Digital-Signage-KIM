import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
from audio_handler import AudioRecorder  # <--- 방금 만든 모듈 불러오기

# ====================================================
# [설정]
# ====================================================
MODEL_PATH = 'kiosk_lip_model.h5'
SHOULDER_WIDTH_THRESHOLD = 0.3 
CENTER_X_MIN = 0.2
CENTER_X_MAX = 0.8
SEQUENCE_LENGTH = 20     
IMG_WIDTH = 100
IMG_HEIGHT = 50
PREDICT_THROTTLE = 3     

# --- 녹음 관련 설정 (NEW) ---
SILENCE_PATIENCE = 1.5   # 입을 다물어도 1.5초 동안은 녹음을 유지함 (숨 고르기 시간)
silence_start_time = 0   # 침묵이 시작된 시간 기록

# 오디오 레코더 초기화
recorder = AudioRecorder()

# 모델 로드
model = load_model(MODEL_PATH)

mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]

# 변수 초기화
frame_buffer = []
frame_counter = 0
current_state = "IDLE"
final_decision = "SILENCE"

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        
        # --- [AUDIO UPDATE] ---
        # 비디오 루프가 돌 때마다 오디오도 틈틈이 읽어야 함
        recorder.update() 

        success, image = cap.read()
        if not success: continue

        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        
        # UI 그리기
        cv2.rectangle(image, (0, 0), (w, 100), (0, 0, 0), -1)
        
        is_locked_on = False

        # [Phase 1: 탐지]
        if results.pose_landmarks:
            left = results.pose_landmarks.landmark[11]
            right = results.pose_landmarks.landmark[12]
            width = abs(left.x - right.x)
            center = (left.x + right.x) / 2
            
            if width > SHOULDER_WIDTH_THRESHOLD and CENTER_X_MIN < center < CENTER_X_MAX:
                is_locked_on = True
                current_state = "INTERACTING"
            else:
                current_state = "TRACKING"
                # 사용자가 멀어지면 즉시 녹음 종료
                if recorder.is_recording:
                    recorder.stop_recording()

        # [Phase 2: 입술 ROI]
        if is_locked_on and results.face_landmarks:
            lip_points = []
            for idx in LIPS_INDICES:
                pt = results.face_landmarks.landmark[idx]
                lip_points.append([int(pt.x * w), int(pt.y * h)])
            
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            img_roi = image[max(0, y_min-10):min(h, y_max+10), max(0, x_min-10):min(w, x_max+10)]

            if img_roi.size > 0:
                processed = cv2.resize(img_roi, (IMG_WIDTH, IMG_HEIGHT)) / 255.0
                frame_buffer.append(processed)
                if len(frame_buffer) > SEQUENCE_LENGTH: frame_buffer.pop(0)
                
                # ROI 보여주기
                cv2.imshow("Mouth", cv2.resize(img_roi, (200, 100)))

        # [Phase 3: 추론 및 녹음 제어]
        if len(frame_buffer) == SEQUENCE_LENGTH and frame_counter % PREDICT_THROTTLE == 0:
            input_data = np.expand_dims(np.array(frame_buffer), axis=0)
            pred = model.predict(input_data, verbose=0)[0][0]
            
            # --- [녹음 로직의 핵심] ---
            if pred > 0.5:
                final_decision = "SPEAKING"
                silence_start_time = 0 # 침묵 타이머 리셋
                
                # 말하기 시작하면 녹음 켜기
                if not recorder.is_recording:
                    recorder.start_recording()
            else:
                final_decision = "SILENCE"
                
                # 말하다가 멈췄을 때 (녹음 중일 때)
                if recorder.is_recording:
                    if silence_start_time == 0:
                        silence_start_time = time.time() # 침묵 시작 시간 기록
                    
                    # 침묵이 일정 시간(1.5초) 이상 지속되면 녹음 종료
                    elif time.time() - silence_start_time > SILENCE_PATIENCE:
                        recorder.stop_recording()
                        silence_start_time = 0
        
        frame_counter += 1

        # [UI 상태 표시]
        rec_status = "RECORDING..." if recorder.is_recording else "Standby"
        rec_color = (0, 0, 255) if recorder.is_recording else (100, 100, 100)
        
        # 상단: 녹음 상태
        cv2.circle(image, (w-50, 50), 20, rec_color, -1)
        cv2.putText(image, rec_status, (w-200, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rec_color, 2)
        
        # 하단: 판정 결과
        cv2.putText(image, f"VAD: {final_decision}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

        cv2.imshow('Kiosk System', image)
        if cv2.waitKey(1) & 0xFF == 27: break

recorder.close()
cap.release()
cv2.destroyAllWindows()