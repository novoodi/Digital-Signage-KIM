import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- [설정값] ---
SHOULDER_WIDTH_THRESHOLD = 0.3  # 테스트 편의를 위해 조금 낮춤
SEQUENCE_LENGTH = 20            # 한 번 저장할 때 20프레임(약 0.7초)을 하나의 묶음으로 저장
DATA_PATH = os.path.join('dataset') # 데이터 저장 경로

# 클래스 정의
actions = np.array(['0_non_speaking', '1_speaking'])

# 폴더 생성 로직
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        os.makedirs(action_path)

mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
ROI_PADDING = 10

cap = cv2.VideoCapture(0)

# --- [녹화 상태 변수] ---
is_recording = False
current_action = None   # 현재 녹화 중인 행동 (0 or 1)
frame_count = 0         # 현재 시퀀스에서 몇 프레임째인지
sequence_idx = 0        # 몇 번째 데이터 파일인지 (자동으로 번호 매김)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        # 전처리
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w, _ = image.shape

        status_text = "Waiting..."
        color = (255, 255, 255)

        if results.pose_landmarks and results.face_landmarks:
            # 간단한 거리 체크 (Phase 1 약식)
            left = results.pose_landmarks.landmark[11]
            right = results.pose_landmarks.landmark[12]
            width = abs(left.x - right.x)

            if width > SHOULDER_WIDTH_THRESHOLD:
                # 입술 ROI 추출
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
                    img_roi = cv2.resize(img_roi, (100, 50)) # 모델 입력을 위해 크기 통일 (100x50)
                    cv2.imshow('ROI', img_roi)

                    # --- [데이터 수집 로직] ---
                    if is_recording:
                        status_text = f"Recording {current_action}... {frame_count}/{SEQUENCE_LENGTH}"
                        color = (0, 0, 255) # 빨간색 (녹화중)
                        
                        # 저장 경로 설정
                        save_path = os.path.join(DATA_PATH, current_action)
                        
                        # 파일명: {시퀀스번호}_{프레임번호}.jpg 
                        # 예: dataset/0_non_speaking/seq0_0.jpg, seq0_1.jpg ...
                        file_name = f"seq{sequence_idx}_{frame_count}.jpg"
                        cv2.imwrite(os.path.join(save_path, file_name), img_roi)
                        
                        frame_count += 1

                        # 시퀀스 하나(20프레임) 완료 시
                        if frame_count == SEQUENCE_LENGTH:
                            is_recording = False
                            frame_count = 0
                            sequence_idx += 1 # 다음 번호로 증가
                            print(f"Sequence {sequence_idx} saved for {current_action}")

                    else:
                        status_text = "Press '0': Non-Speaking, '1': Speaking"
                        color = (0, 255, 0)

        # UI 텍스트
        cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow('Data Collector', image)

        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == 27: # ESC
            break
        elif key == ord('0') and not is_recording: # 0번 키: 말 안함
            is_recording = True
            current_action = '0_non_speaking'
            # 폴더 내 기존 파일 개수 확인해서 인덱스 꼬이지 않게 조정 (생략 가능하나 안전장치)
            # 여기서는 간단히 실행할 때마다 sequence_idx가 계속 증가한다고 가정
        elif key == ord('1') and not is_recording: # 1번 키: 말함
            is_recording = True
            current_action = '1_speaking'

cap.release()
cv2.destroyAllWindows()