import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout, GlobalAveragePooling2D, GRU
from tensorflow.keras.applications import MobileNetV2

# --- [설정값] ---
DATA_PATH = 'dataset'
CLASSES = ['0_non_speaking', '1_speaking']
SEQUENCE_LENGTH = 20  # 수집할 때 설정한 시퀀스 길이 (20프레임)
IMG_WIDTH = 100
IMG_HEIGHT = 50

# --- [1. 데이터 로드 및 전처리] ---
def load_data():
    sequences = []
    labels = []
    
    print("데이터 로딩 시작...")
    
    for label_idx, action in enumerate(CLASSES):
        action_path = os.path.join(DATA_PATH, action)
        if not os.path.exists(action_path):
            print(f"경고: {action_path} 폴더가 없습니다. 데이터를 먼저 수집하세요.")
            continue
            
        # 파일 목록 가져오기
        files = os.listdir(action_path)
        # 'seq0_0.jpg' 같은 형식이므로 '_' 앞부분(seq 번호)만 추출해서 유니크한 시퀀스 ID 찾기
        seq_ids = set([f.split('_')[0] for f in files if f.endswith('.jpg')])
        
        print(f"클래스 '{action}': 총 {len(seq_ids)}개의 시퀀스 발견")

        for seq_id in seq_ids:
            window = []
            is_valid_sequence = True
            
            # 0번부터 19번 프레임까지 순서대로 로드
            for frame_num in range(SEQUENCE_LENGTH):
                file_name = f"{seq_id}_{frame_num}.jpg"
                file_path = os.path.join(action_path, file_name)
                
                if not os.path.exists(file_path):
                    is_valid_sequence = False
                    break
                
                img = cv2.imread(file_path)
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                img = img / 255.0 # 정규화 (0~1 사이 값으로 변환)
                window.append(img)
            
            if is_valid_sequence:
                sequences.append(window)
                labels.append(label_idx) # 0 or 1

    print(f"로딩 완료! 총 데이터 개수: {len(sequences)}개")
    return np.array(sequences), np.array(labels)

X, y = load_data()

if len(X) == 0:
    print("데이터가 없습니다! train.py를 종료합니다.")
    exit()

# 학습용/검증용 데이터 분리 (8:2)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- [2. 모델 설계 (Hybrid: CNN + RNN)] ---
# MobileNetV2는 이미지 특징 추출에 탁월하며 가볍습니다.
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
base_model.trainable = False # 기존 학습된 가중치 고정 (Transfer Learning)

model = Sequential()

# (1) TimeDistributed: 20장의 이미지를 각각 CNN에 통과시킵니다.
model.add(TimeDistributed(base_model, input_shape=(SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, 3)))
model.add(TimeDistributed(GlobalAveragePooling2D())) # 특징 맵 압축

# (2) RNN (GRU): 시간의 흐름(순서)을 분석합니다.
model.add(GRU(64, return_sequences=False)) # 64개의 특징으로 요약
model.add(Dropout(0.5)) # 과적합 방지

# (3) Output Layer: 0(비발화) 또는 1(발화) 판별
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid')) # 이진 분류이므로 sigmoid

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- [3. 모델 학습] ---
print("\n모델 학습 시작 (RTX 3060 가동)...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,          # 전체 데이터 반복 횟수 (데이터가 적으면 늘리세요)
    batch_size=4        # 한 번에 처리할 데이터 묶음
)

# --- [4. 결과 저장 및 시각화] ---
model.save('kiosk_lip_model.h5')
print("\n모델 저장 완료: kiosk_lip_model.h5")

# 학습 그래프 그리기
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()
plt.show()