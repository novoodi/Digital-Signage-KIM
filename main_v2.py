import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
from audio_handler import AudioRecorder  # 오디오 모듈 불러오기

# ====================================================
# [설정값 수정: V2 모델 적용]
# ====================================================
# 방금 학습한 모델 파일명 (train_v2.py 결과물)
MODEL_PATH = 'kiosk_vad_model_v2_aug.h5' 

# 시퀀스 길이 변경 (20 -> 90) **가장 중요**
SEQUENCE_LENGTH = 90 

SHOULDER_WIDTH_THRESHOLD = 0.3 
CENTER_X_MIN = 0.2
CENTER_X_MAX = 0.8
IMG_WIDTH = 100
IMG_HEIGHT = 50
PREDICT_THROTTLE = 3  # 3프레임마다 한 번씩 예측

# --- 녹음 관련 설정 ---
SILENCE_PATIENCE = 1.5   # 말하다가 1.5초 조용하면 녹음 종료
silence_start_time = 0   

# ====================================================
# [초기화]
# ====================================================
print(f">>> V2 모델 로딩 중... ({MODEL_PATH})")
try:
    model = load_model(MODEL_PATH)
    print(">>> 모델 로딩 완료!")
except Exception as e:
    print(f"!!! 모델 로드 실패: {e}")
    print("파일 경로를 확인하거나 train_v2.py를 먼저 실행했는지 확인하세요.")
    exit()

recorder = AudioRecorder()
mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]

frame_buffer = []
frame_counter = 0
current_state = "IDLE"
final_decision = "SILENCE"

cap = cv2.VideoCapture(0)

# ====================================================
# [메인 루프]
# ====================================================
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        
        # 1. 오디오 업데이트 (버퍼링)
        recorder.update() 

        success, image = cap.read()
        if not success: continue

        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        
        # UI: 상단 바
        cv2.rectangle(image, (0, 0), (w, 100), (0, 0, 0), -1)
        
        is_locked_on = False

        # ---------------------------------------------------------
        # [Phase 1: 사용자 탐지]
        # ---------------------------------------------------------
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
                # 사용자가 사라지면 녹음 즉시 종료
                if recorder.is_recording:
                    recorder.stop_recording()

        # ---------------------------------------------------------
        # [Phase 2: 입술 ROI 추출]
        # ---------------------------------------------------------
        if is_locked_on and results.face_landmarks:
            lip_points = []
            for idx in LIPS_INDICES:
                pt = results.face_landmarks.landmark[idx]
                lip_points.append([int(pt.x * w), int(pt.y * h)])
            
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)
            
            # 패딩 및 크롭
            img_roi = image[max(0, y_min-10):min(h, y_max+10), max(0, x_min-10):min(w, x_max+10)]

            if img_roi.size > 0:
                # 전처리: (100, 50) 리사이즈 & 정규화
                processed = cv2.resize(img_roi, (IMG_WIDTH, IMG_HEIGHT)) / 255.0
                
                frame_buffer.append(processed)
                
                # 버퍼 크기 유지 (90프레임 = 3초)
                if len(frame_buffer) > SEQUENCE_LENGTH: 
                    frame_buffer.pop(0)
                
                # 화면에 입술 ROI 보여주기 (PIP)
                cv2.imshow("Mouth ROI", cv2.resize(img_roi, (200, 100)))

        # ---------------------------------------------------------
        # [Phase 3: 추론 및 녹음 제어]
        # ---------------------------------------------------------
        # 버퍼가 꽉 찼을 때(3초 데이터 확보)만 예측 시작
        if len(frame_buffer) == SEQUENCE_LENGTH and frame_counter % PREDICT_THROTTLE == 0:
            
            # 차원 확장: (1, 90, 50, 100, 3)
            input_data = np.expand_dims(np.array(frame_buffer), axis=0)
            
            # 모델 예측
            pred = model.predict(input_data, verbose=0)[0][0]
            
            # --- [녹음 로직] ---
            if pred > 0.5:
                final_decision = "SPEAKING"
                silence_start_time = 0 # 침묵 리셋
                
                # 말하기 시작하면 녹음 ON
                if not recorder.is_recording:
                    recorder.start_recording()
            else:
                final_decision = "SILENCE"
                
                # 말하다가 멈췄을 때 (녹음 중일 때)
                if recorder.is_recording:
                    if silence_start_time == 0:
                        silence_start_time = time.time()
                    
                    # 1.5초 이상 침묵 시 녹음 OFF
                    elif time.time() - silence_start_time > SILENCE_PATIENCE:
                        recorder.stop_recording()
                        silence_start_time = 0
        
        frame_counter += 1

        # ---------------------------------------------------------
        # [UI 상태 표시]
        # ---------------------------------------------------------
        rec_status = "RECORDING..." if recorder.is_recording else "Standby"
        rec_color = (0, 0, 255) if recorder.is_recording else (100, 100, 100)
        
        # 녹음 상태 (우상단)
        cv2.circle(image, (w-50, 50), 20, rec_color, -1)
        cv2.putText(image, rec_status, (w-200, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rec_color, 2)
        
        # VAD 결과 (좌하단)
        result_color = (0, 255, 0) if final_decision == "SPEAKING" else (0, 0, 255)
        cv2.putText(image, f"VAD: {final_decision}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, result_color, 2)

        # 버퍼 상태 표시 (초기 로딩바)
        if len(frame_buffer) < SEQUENCE_LENGTH:
            loading_text = f"Buffering... {len(frame_buffer)}/{SEQUENCE_LENGTH}"
            cv2.putText(image, loading_text, (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('Kiosk VAD System v2 (Long Sequence)', image)
        if cv2.waitKey(1) & 0xFF == 27: break

recorder.close()
cap.release()
cv2.destroyAllWindows()