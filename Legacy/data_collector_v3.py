import cv2
import mediapipe as mp
import numpy as np
import os
import random
import time  # 시간 측정을 위해 필요

# --- [설정값] ---
SHOULDER_WIDTH_THRESHOLD = 0.3
SEQUENCE_LENGTH = 20
DATA_PATH = os.path.join('dataset_scripted') 
IMG_WIDTH = 100
IMG_HEIGHT = 50
COUNTDOWN_SEC = 3  # 카운트다운 시간 (3초)

# --- [대본(Script) 정의] ---
SCRIPTS = {
    '0_non_speaking': [
        "Neutral (Just stare)",       
        "Smile (Show teeth)",         
        "Yawn (Open mouth wide)",     
        "Nod Head (Yes)",             
        "Shake Head (No)",            
        "Chewing / Biting lips",      
        "Look around",                
    ],
    '1_speaking': [
        "Say: Hello / An-nyeong",     
        "Say: Yes / Ne",              
        "Say: No / A-ni-yo",          
        "Say: Order / Ju-mun",        
        "Say: Payment / Gyeol-je",    
        "Say: Americano",             
        "Say: Thank you",             
        "Say: Receipt / Young-su-jung", 
        "Say: 1, 2, 3, 4, 5",         
        "Say: Take out, please"       
    ]
}

# 클래스 및 폴더 생성
actions = np.array(['0_non_speaking', '1_speaking'])
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        os.makedirs(action_path)

mp_holistic = mp.solutions.holistic
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
ROI_PADDING = 10

cap = cv2.VideoCapture(0)

# 상태 변수
is_recording = False
is_counting_down = False  # 카운트다운 중인지 확인하는 변수
countdown_start_time = 0  # 카운트다운 시작 시간

current_action = None
frame_count = 0
sequence_idx = 0
current_mission = "Press '0' or '1' to start"

# 기존 파일 인덱스 확인
for action in actions:
    path = os.path.join(DATA_PATH, action)
    if os.path.exists(path):
        files = os.listdir(path)
        if files:
            indices = [int(f.split('_')[0].replace('seq', '')) for f in files if 'seq' in f]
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

        # 화면 상단 정보창
        cv2.rectangle(image, (0, 0), (w, 150), (0, 0, 0), -1)

        if results.pose_landmarks and results.face_landmarks:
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
                    image[h-60:h-10, w-110:w-10] = cv2.resize(img_roi, (100, 50))
                    cv2.rectangle(image, (w-110, h-60), (w-10, h-10), (255, 255, 255), 1)

                    # ---------------------------------------------------------
                    # [로직 1: 카운트다운 처리]
                    # ---------------------------------------------------------
                    if is_counting_down:
                        elapsed_time = time.time() - countdown_start_time
                        remaining_time = COUNTDOWN_SEC - elapsed_time

                        if remaining_time <= 0:
                            # 카운트다운 끝! 녹화 시작
                            is_counting_down = False
                            is_recording = True
                        else:
                            # 카운트다운 숫자 표시 (화면 중앙에 크게)
                            cv2.putText(image, str(int(remaining_time) + 1), (w//2 - 50, h//2), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 255), 5)
                            
                            status_text = f"Get Ready... ({current_action})"
                            status_color = (0, 255, 255) # 노란색

                    # ---------------------------------------------------------
                    # [로직 2: 실제 녹화]
                    # ---------------------------------------------------------
                    elif is_recording:
                        status_text = "RECORDING NOW!"
                        status_color = (0, 0, 255) # 빨간색
                        
                        # 화면에 빨간 테두리 깜빡임 효과
                        cv2.rectangle(image, (0,0), (w,h), (0,0,255), 10)
                        
                        save_path = os.path.join(DATA_PATH, current_action)
                        file_name = f"seq{sequence_idx}_{frame_count}.jpg"
                        cv2.imwrite(os.path.join(save_path, file_name), img_roi_disp)
                        
                        frame_count += 1
                        if frame_count == SEQUENCE_LENGTH:
                            is_recording = False
                            frame_count = 0
                            sequence_idx += 1
                            current_mission = "Done! Press '0' or '1'"

                    else:
                        status_text = "STANDBY"
                        status_color = (0, 255, 0)

                    # UI 텍스트
                    cv2.putText(image, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                    
                    # 미션은 항상 보여줌 (카운트다운 때 읽으라고)
                    cv2.putText(image, f"MISSION:", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                    cv2.putText(image, current_mission, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            
            else:
                cv2.putText(image, "Come Closer", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Data Collector V4 (Countdown)', image)

        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == 27: 
            break
        # 녹화중도 아니고, 카운트다운 중도 아닐 때만 키 입력 받음
        elif key == ord('0') and not is_recording and not is_counting_down:
            current_action = '0_non_speaking'
            current_mission = random.choice(SCRIPTS['0_non_speaking'])
            # 바로 녹화하지 않고 카운트다운 시작
            is_counting_down = True
            countdown_start_time = time.time()
            
        elif key == ord('1') and not is_recording and not is_counting_down:
            current_action = '1_speaking'
            current_mission = random.choice(SCRIPTS['1_speaking'])
            # 바로 녹화하지 않고 카운트다운 시작
            is_counting_down = True
            countdown_start_time = time.time()

cap.release()
cv2.destroyAllWindows()