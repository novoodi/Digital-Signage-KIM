import cv2
import mediapipe as mp
import numpy as np

# MediaPipe 초기화
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic

# 웹캠 설정 (0번이 기본 카메라)
cap = cv2.VideoCapture(0)

# Holistic 모델 로드 (손 추적은 끄고, 얼굴과 포즈만 사용)
# min_detection_confidence: 탐지 민감도 (높을수록 확실한 것만 탐지)
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=True) as holistic: # 입술 정밀도를 위해 True 설정

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("웹캠을 찾을 수 없습니다.")
            continue

        # 성능 향상을 위해 이미지 쓰기 불가로 설정 후 RGB 변환
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 추론 수행 (여기서 핵심 데이터가 나옵니다)
        results = holistic.process(image)

        # 이미지 다시 그리기 모드로 변경 및 BGR 변환
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 1. 얼굴 랜드마크 그리기
        mp_drawing.draw_landmarks(
            image,
            results.face_landmarks,
            mp_holistic.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        # 2. 포즈(몸) 랜드마크 그리기
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

        # 데이터 확인용 (개발자 디버깅)
        if results.pose_landmarks:
            # 코(Nose)의 좌표를 가져와 봅니다. (0번 인덱스가 코입니다)
            nose = results.pose_landmarks.landmark[0]
            cv2.putText(image, f"Nose: ({nose.x:.2f}, {nose.y:.2f})", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Kiosk Interaction System - Phase 1 Debug', image)
        
        # ESC 키를 누르면 종료
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()