import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# --- [설정값] ---
SHOULDER_WIDTH_THRESHOLD = 0.5
CENTER_X_MIN = 0.3
CENTER_X_MAX = 0.7

# 입술 주변 여백 (너무 타이트하게 자르면 입 벌릴 때 잘림)
ROI_PADDING = 20 

# MediaPipe Face Mesh의 입술(바깥 라인) 인덱스들
# 468개 점 중에서 입술 윤곽에 해당하는 점들입니다.
LIPS_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 267, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=True) as holistic:

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        # 전처리
        h, w, _ = image.shape
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        status_text = "Searching..."
        status_color = (100, 100, 100)

        # 1. 사람 탐지 확인
        if results.pose_landmarks and results.face_landmarks:
            # Pose 좌표
            landmarks = results.pose_landmarks.landmark
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]

            # Phase 1 로직 (거리/위치 계산)
            shoulder_width = abs(left_shoulder.x - right_shoulder.x)
            body_center_x = (left_shoulder.x + right_shoulder.x) / 2
            
            is_close = shoulder_width > SHOULDER_WIDTH_THRESHOLD
            is_centered = CENTER_X_MIN < body_center_x < CENTER_X_MAX

            if is_close and is_centered:
                status_text = "TARGET LOCKED - Extracting Lips"
                status_color = (0, 255, 0)

                # --- [Phase 2: 입술 ROI 추출 로직] ---
                
                # 1. 입술 랜드마크들의 (x, y) 좌표 수집
                lip_points = []
                for idx in LIPS_INDICES:
                    pt = results.face_landmarks.landmark[idx]
                    # 정규화 좌표(0~1)를 픽셀 좌표로 변환
                    px = int(pt.x * w)
                    py = int(pt.y * h)
                    lip_points.append([px, py])
                
                # 2. Bounding Box 계산 (최소/최대 x, y 찾기)
                lip_points = np.array(lip_points)
                x_min, y_min = np.min(lip_points, axis=0)
                x_max, y_max = np.max(lip_points, axis=0)

                # 3. 여백(Padding) 추가 및 경계 처리 (이미지 밖으로 안 나가게)
                x1 = max(0, x_min - ROI_PADDING)
                y1 = max(0, y_min - ROI_PADDING)
                x2 = min(w, x_max + ROI_PADDING)
                y2 = min(h, y_max + ROI_PADDING)

                # 4. 이미지 크롭 (Numpy Slicing)
                # 주의: 이미지 배열은 [높이(y), 너비(x)] 순서임
                lip_roi = image[y1:y2, x1:x2]

                # 5. 시각화: 얼굴에 네모 박스 그리기
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 2)

                # 6. 시각화: 잘린 입술만 별도 창에 띄우기
                if lip_roi.size > 0: # 유효한 이미지만
                    # 너무 작아서 안 보일까봐 3배 확대해서 보여줌
                    lip_roi_display = cv2.resize(lip_roi, None, fx=3, fy=3)
                    cv2.imshow('Lip ROI (Input for Phase 3)', lip_roi_display)

            else:
                status_text = "Move Closer to Center"
                status_color = (0, 165, 255)
                # 타겟 아니면 입술 창 닫기 (선택사항)
                # cv2.destroyWindow('Lip ROI (Input for Phase 3)')

        cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.imshow('Main Camera', image)

        if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()