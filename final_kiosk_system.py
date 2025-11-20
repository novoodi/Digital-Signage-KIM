import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time

# ====================================================
# [1. 시스템 설정 및 상수 정의]
# ====================================================

# --- 모델 경로 ---
MODEL_PATH = 'kiosk_lip_model.h5'

# --- Phase 1: 탐지 임계값 ---
# 어깨 너비가 화면의 30% 이상이어야 인식 (거리 조건)
SHOULDER_WIDTH_THRESHOLD = 0.3 
# 사용자가 화면 중앙 20%~80% 사이에 있어야 인식 (위치 조건)
CENTER_X_MIN = 0.2
CENTER_X_MAX = 0.8

# --- Phase 2 & 3: 데이터 처리 설정 ---
IMG_WIDTH = 100
IMG_HEIGHT = 50
SEQUENCE_LENGTH = 20     # 모델 입력 시퀀스 길이
ROI_PADDING = 10         # 입술 주변 여백
PREDICT_THROTTLE = 3     # 3프레임마다 한 번씩 예측 (부하 조절)

# --- 시각화 색상 (BGR) ---
COLOR_WAIT = (50, 50, 50)      # 대기 중 (회색)
COLOR_READY = (0, 255, 255)    # 사용자 감지됨 (노랑)
COLOR_SPEAKING = (0, 255, 0)   # 말함 (초록)
COLOR_SILENCE = (0, 0, 255)    # 안 말함 (빨강)

# ====================================================
# [2. 초기화 작업]
# ====================================================

print(">>> [시스템 시작] 모델을 GPU 메모리에 로드합니다...")
try:
    model = load_model(MODEL_PATH)
    print(">>> [모델 로드 완료] MobileNetV2 + GRU Hybrid Model")
except Exception as e:
    print(f"!!! 모델 로드 실패: {e}")
    exit()

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# 입술 외곽선 랜드마크 인덱스
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]

# 변수 초기화
frame_buffer = []
frame_counter = 0
current_state = "IDLE"  # 상태: IDLE, TRACKING, INTERACTING
final_decision = "SILENCE"
confidence_score = 0.0

cap = cv2.VideoCapture(0)

# ====================================================
# [3. 메인 루프]
# ====================================================
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=True) as holistic:

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        # 1. 이미지 전처리
        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        
        # UI 기본 레이아웃 (상단 바)
        cv2.rectangle(image, (0, 0), (w, 100), (0, 0, 0), -1)

        # 가이드라인 그리기 (중앙 영역 표시)
        cv2.line(image, (int(w*CENTER_X_MIN), 0), (int(w*CENTER_X_MIN), h), (100, 100, 100), 1)
        cv2.line(image, (int(w*CENTER_X_MAX), 0), (int(w*CENTER_X_MAX), h), (100, 100, 100), 1)

        user_detected = False
        is_locked_on = False

        # ---------------------------------------------------------
        # [Phase 1: 목표 사용자 탐지 및 추적]
        # ---------------------------------------------------------
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]

            # 거리(어깨 너비) 및 위치 계산
            shoulder_width = abs(left_shoulder.x - right_shoulder.x)
            body_center_x = (left_shoulder.x + right_shoulder.x) / 2
            
            # 조건 검사
            is_close = shoulder_width > SHOULDER_WIDTH_THRESHOLD
            is_centered = CENTER_X_MIN < body_center_x < CENTER_X_MAX
            
            user_detected = True

            # 시각화: 어깨 선 그리기
            p1 = (int(left_shoulder.x * w), int(left_shoulder.y * h))
            p2 = (int(right_shoulder.x * w), int(right_shoulder.y * h))
            
            if is_close and is_centered:
                is_locked_on = True
                current_state = "INTERACTING"
                line_color = COLOR_READY
                # 잠금 표시 (Target Box)
                cv2.rectangle(image, (int(w*0.2), int(h*0.1)), (int(w*0.8), int(h*0.9)), COLOR_READY, 2)
            else:
                current_state = "TRACKING (Move Closer/Center)"
                line_color = COLOR_WAIT
                # 버퍼 초기화 (조건 불만족 시 문맥 끊기)
                frame_buffer = []
                final_decision = "SILENCE"
            
            cv2.line(image, p1, p2, line_color, 3)
        else:
            current_state = "IDLE (No User)"
            frame_buffer = []

        # ---------------------------------------------------------
        # [Phase 2: 입술 ROI 추출 및 전처리]
        # ---------------------------------------------------------
        if is_locked_on and results.face_landmarks:
            # 입술 좌표 추출
            lip_points = []
            for idx in LIPS_INDICES:
                pt = results.face_landmarks.landmark[idx]
                lip_points.append([int(pt.x * w), int(pt.y * h)])
            
            lip_points = np.array(lip_points)
            x_min, y_min = np.min(lip_points, axis=0)
            x_max, y_max = np.max(lip_points, axis=0)

            # ROI Crop
            img_roi = image[max(0, y_min-ROI_PADDING):min(h, y_max+ROI_PADDING),
                            max(0, x_min-ROI_PADDING):min(w, x_max+ROI_PADDING)]

            if img_roi.size > 0:
                # 모델 입력용 전처리
                roi_processed = cv2.resize(img_roi, (IMG_WIDTH, IMG_HEIGHT))
                roi_input = roi_processed / 255.0
                
                frame_buffer.append(roi_input)
                if len(frame_buffer) > SEQUENCE_LENGTH:
                    frame_buffer.pop(0)

                # 화면 우측 하단에 입술 ROI 띄우기 (PIP 모드)
                roi_display = cv2.resize(roi_processed, (200, 100))
                image[h-110:h-10, w-210:w-10] = roi_display
                cv2.rectangle(image, (w-210, h-110), (w-10, h-10), (255, 255, 255), 1)
                cv2.putText(image, "Input ROI", (w-205, h-90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # ---------------------------------------------------------
        # [Phase 3: 발화 의도 감지 (Inference)]
        # ---------------------------------------------------------
        if len(frame_buffer) == SEQUENCE_LENGTH and frame_counter % PREDICT_THROTTLE == 0:
            # (1, 20, 50, 100, 3) 차원
            input_tensor = np.expand_dims(np.array(frame_buffer), axis=0)
            
            # 예측
            pred = model.predict(input_tensor, verbose=0)[0][0]
            confidence_score = pred
            
            if pred > 0.5: # 임계값 (조절 가능)
                final_decision = "SPEAKING"
            else:
                final_decision = "SILENCE"
        
        frame_counter += 1

        # ---------------------------------------------------------
        # [UI 출력]
        # ---------------------------------------------------------
        # 1. 시스템 상태
        cv2.putText(image, f"SYSTEM: {current_state}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # 2. 최종 판정 결과 (크게 표시)
        if current_state == "INTERACTING":
            if final_decision == "SPEAKING":
                result_color = COLOR_SPEAKING
                msg = f"SPEAKING ({confidence_score*100:.1f}%)"
            else:
                result_color = COLOR_SILENCE
                msg = f"SILENCE ({confidence_score*100:.1f}%)"
            
            cv2.putText(image, msg, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, result_color, 3)
            
            # 입 주변에 판정 결과에 따른 박스 그리기
            if 'x_min' in locals():
                 cv2.rectangle(image, (x_min-10, y_min-10), (x_max+10, y_max+10), result_color, 2)

        else:
            cv2.putText(image, "Waiting for User...", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)

        cv2.imshow('Kiosk Interactive System (Final)', image)
        if cv2.waitKey(1) & 0xFF == 27: # ESC 종료
            break

cap.release()
cv2.destroyAllWindows()