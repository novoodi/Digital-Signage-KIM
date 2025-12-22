import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

cap = cv2.VideoCapture(0)

# --- [설정값 / 파라미터] ---
# 1. 상호작용으로 간주할 최소 어깨 너비 (화면 너비 대비 비율)
## 거리에 더 집중하기 위해 임계값을 높임 (0.25 -> 0.6)
SHOULDER_WIDTH_THRESHOLD = 0.6

# 중앙 조건은 살짝 더 너그럽게 (0.3/0.7 -> 0.2/0.8)
CENTER_X_MIN = 0.2
CENTER_X_MAX = 0.8

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=True) as holistic:

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        # 이미지 크기 및 전처리
        h, w, _ = image.shape
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        status_text = "NO USER"
        status_color = (100, 100, 100) # 회색

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]

            shoulder_width = abs(left_shoulder.x - right_shoulder.x)
            body_center_x = (left_shoulder.x + right_shoulder.x) / 2

            # 조건 검사
            is_close = shoulder_width > SHOULDER_WIDTH_THRESHOLD
            is_centered = CENTER_X_MIN < body_center_x < CENTER_X_MAX

            # --- [여기가 핵심! 왜 안 되는지 알려줌] ---
            if is_close and is_centered:
                status_text = "TARGET LOCKED (OK)"
                status_color = (0, 255, 0) # 초록
            elif not is_close:
                status_text = "TOO FAR (Come Closer)" # 거리가 문제
                status_color = (0, 165, 255) # 주황
            elif not is_centered:
                status_text = "NOT CENTERED (Move Middle)" # 위치가 문제
                status_color = (0, 255, 255) # 노랑

            # 시각화 가이드라인 (박스 그리기)
            h, w, _ = image.shape
            # 중앙 영역 표시 (파란 박스)
            cv2.rectangle(image, 
                          (int(CENTER_X_MIN * w), 0), 
                          (int(CENTER_X_MAX * w), h), 
                          (255, 0, 0), 1)
            
            # 어깨 선 그리기
            p1 = (int(left_shoulder.x * w), int(left_shoulder.y * h))
            p2 = (int(right_shoulder.x * w), int(right_shoulder.y * h))
            cv2.line(image, p1, p2, status_color, 3)

            # 수치 디버깅
            info = f"Width: {shoulder_width:.2f} (Target > {SHOULDER_WIDTH_THRESHOLD})"
            cv2.putText(image, info, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(image, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        cv2.imshow('Debug Phase 1', image)
        if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()