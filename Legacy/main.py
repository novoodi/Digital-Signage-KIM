import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time

# --- [설정값] ---
SHOULDER_WIDTH_THRESHOLD = 0.3
SEQUENCE_LENGTH = 20   # 모델이 학습한 프레임 길이
IMG_WIDTH = 100
IMG_HEIGHT = 50
MODEL_PATH = 'kiosk_lip_model.h5'

# --- [모델 로드] ---
print("모델을 불러오는 중입니다... (잠시 대기)")
model = load_model(MODEL_PATH)
print("모델 로드 완료! 시스템을 시작합니다.")

# --- [초기화] ---
mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
ROI_PADDING = 10

# 입술 이미지를 담을 큐 (Buffer)
frame_buffer = []

cap = cv2.VideoCapture(0)

# 쿨타임 적용 (매 프레임 예측하면 너무 빠르니 3프레임마다 예측)
predict_skip_frames = 3
frame_counter = 0

# 결과 텍스트 저장용
prediction_text = "Ready"
prediction_color = (200, 200, 200)
prediction_score = 0.0

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        # 전처리
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w, _ = image.shape

        # 기본 상태
        status_text = "Searching User..."
        
        # 1. 사람 탐지
        if results.pose_landmarks and results.face_landmarks:
            left = results.pose_landmarks.landmark[11]
            right = results.pose_landmarks.landmark[12]
            width = abs(left.x - right.x)

            # 2. 거리/위치 조건 만족 시 (Phase 1)
            if width > SHOULDER_WIDTH_THRESHOLD:
                status_text = "Monitoring..."
                
                # 3. 입술 ROI 추출 (Phase 2)
                lip_points = []
                for idx in LIPS_INDICES:
                    pt = results.face_landmarks.landmark[idx]
                    lip_points.append([int(pt.x * w), int(pt.y * h)])
                
                lip_points = np.array(lip_points)
                x_min, y_min = np.min(lip_points, axis=0)
                x_max, y_max = np.max(lip_points, axis=0)

                img_roi = image[max(0, y_min-ROI_PADDING):min(h, y_max+ROI_PADDING),
                                max(0, x_min-ROI_PADDING):min(w, x_max+ROI_PADDING)]

                if img_roi.size > 0:
                    # 모델 입력 형식에 맞게 변환 (Resize -> Normalize)
                    roi_processed = cv2.resize(img_roi, (IMG_WIDTH, IMG_HEIGHT))
                    roi_normalized = roi_processed / 255.0
                    
                    # 버퍼에 추가
                    frame_buffer.append(roi_normalized)
                    
                    # 버퍼가 너무 커지면 앞부분 삭제 (Sliding Window)
                    if len(frame_buffer) > SEQUENCE_LENGTH:
                        frame_buffer.pop(0)

                    # 시각화 (잘린 입술 보여주기)
                    cv2.imshow('Lip ROI', roi_processed)

                    # --- [Phase 3: AI 추론] ---
                    # 버퍼가 꽉 찼고(20장), 예측 주기가 되었을 때 실행
                    if len(frame_buffer) == SEQUENCE_LENGTH and frame_counter % predict_skip_frames == 0:
                        
                        # (1, 20, 50, 100, 3) 형태로 차원 확장
                        input_data = np.expand_dims(np.array(frame_buffer), axis=0)
                        
                        # 예측 수행
                        pred = model.predict(input_data, verbose=0)[0][0]
                        prediction_score = pred
                        
                        # 임계값 0.5 기준 (0.5보다 크면 말함, 작으면 안 말함)
                        if pred > 0.5:
                            prediction_text = "SPEAKING"
                            prediction_color = (0, 255, 0) # 초록색
                        else:
                            prediction_text = "SILENCE"
                            prediction_color = (0, 0, 255) # 빨간색

                frame_counter += 1

            else:
                # 거리가 멀어지면 버퍼 초기화 (오인식 방지)
                frame_buffer = []
                prediction_text = "Too Far"
                prediction_color = (100, 100, 100)

        # --- [UI 그리기] ---
        # 결과 박스
        cv2.rectangle(image, (0, 0), (w, 80), (0, 0, 0), -1) # 상단 검은 배경
        
        # 상태 메시지
        cv2.putText(image, f"Status: {status_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # 결과 텍스트 (크게)
        cv2.putText(image, f"{prediction_text} ({prediction_score:.2f})", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, prediction_color, 3)

        cv2.imshow('Kiosk VAD System (Final)', image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()