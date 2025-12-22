import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- [설정값 변경] ---
# 문장을 말하기 위해 시간을 3초로 늘립니다.
SEQUENCE_LENGTH = 90  # 90프레임 (약 3초)
COUNTDOWN_SEC = 3     # 카운트다운 3초

# 폴더명을 새로 만듭니다 (기존 짧은 데이터와 섞이지 않게)
DATA_PATH = os.path.join('dataset_v2_long') 

SHOULDER_WIDTH_THRESHOLD = 0.3
IMG_WIDTH = 100
IMG_HEIGHT = 50

# 클래스 및 폴더 생성
actions = ['0_non_speaking', '1_speaking']
for action in actions:
    os.makedirs(os.path.join(DATA_PATH, action), exist_ok=True)

mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
ROI_PADDING = 10

cap = cv2.VideoCapture(0)

# 상태 변수
is_recording = False
is_counting_down = False
countdown_start_time = 0
current_action = None
frame_count = 0
sequence_idx = 0

# 이어쓰기 로직
for action in actions:
    path = os.path.join(DATA_PATH, action)
    if os.path.exists(path):
        files = os.listdir(path)
        if files:
            # 파일명 형식 체크 후 인덱스 추출
            indices = []
            for f in files:
                if 'seq' in f:
                    try:
                        idx = int(f.split('_')[0].replace('seq', ''))
                        indices.append(idx)
                    except: pass
            if indices:
                sequence_idx = max(indices) + 1

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w, _ = image.shape

        # 상단 정보창
        cv2.rectangle(image, (0, 0), (w, 100), (0, 0, 0), -1)

        if results.pose_landmarks and results.face_landmarks:
            # 거리 체크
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

                img_roi = image[max(0, y_min-ROI_PADDING):min(h, y_max+ROI_PADDING),
                                max(0, x_min-ROI_PADDING):min(w, x_max+ROI_PADDING)]
                
                if img_roi.size > 0:
                    img_roi_disp = cv2.resize(img_roi, (100, 50))
                    image[h-60:h-10, w-110:w-10] = img_roi_disp
                    cv2.rectangle(image, (w-110, h-60), (w-10, h-10), (255, 255, 255), 1)

                    # [1] 카운트다운
                    if is_counting_down:
                        elapsed = time.time() - countdown_start_time
                        remaining = COUNTDOWN_SEC - elapsed
                        
                        if remaining <= 0:
                            is_counting_down = False
                            is_recording = True
                        else:
                            # 화면 중앙 카운트다운 숫자
                            cv2.putText(image, str(int(remaining) + 1), (w//2 - 50, h//2), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 255), 5)
                            status_text = f"Get Ready... ({current_action})"
                            status_color = (0, 255, 255)

                    # [2] 녹화 중 (90프레임 = 약 3초)
                    elif is_recording:
                        status_text = "RECORDING (3 sec)"
                        status_color = (0, 0, 255)
                        cv2.rectangle(image, (0,0), (w,h), (0,0,255), 10) # 빨간 테두리

                        save_path = os.path.join(DATA_PATH, current_action)
                        file_name = f"seq{sequence_idx}_{frame_count}.jpg"
                        cv2.imwrite(os.path.join(save_path, file_name), img_roi_disp)
                        
                        frame_count += 1
                        if frame_count == SEQUENCE_LENGTH:
                            is_recording = False
                            frame_count = 0
                            sequence_idx += 1
                            print(f"Saved: Sequence {sequence_idx-1}")

                    else:
                        status_text = "Press '0' (Non-Speak) or '1' (Speak)"
                        status_color = (0, 255, 0)

                    # 상태 텍스트
                    cv2.putText(image, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                    
                    # 수집 현황 표시
                    cnt0 = len(os.listdir(os.path.join(DATA_PATH, '0_non_speaking'))) // SEQUENCE_LENGTH
                    cnt1 = len(os.listdir(os.path.join(DATA_PATH, '1_speaking'))) // SEQUENCE_LENGTH
                    cv2.putText(image, f"Sets: 0({cnt0}) / 1({cnt1})", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            else:
                cv2.putText(image, "Come Closer", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Data Collector V5 (Long)', image)

        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        elif key == ord('0') and not is_recording and not is_counting_down:
            current_action = '0_non_speaking'
            is_counting_down = True
            countdown_start_time = time.time()
        elif key == ord('1') and not is_recording and not is_counting_down:
            current_action = '1_speaking'
            is_counting_down = True
            countdown_start_time = time.time()

cap.release()
cv2.destroyAllWindows()