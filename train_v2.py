import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout, GlobalAveragePooling2D, GRU
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import load_model

# --- [설정값 수정] ---
DATA_PATH = 'dataset_v2_long'  # 데이터 폴더명
CLASSES = ['0_non_speaking', '1_speaking']
SEQUENCE_LENGTH = 90  # 90프레임 (3초)
IMG_WIDTH = 100
IMG_HEIGHT = 50

# --- [1. 데이터 로드 및 증강] ---
def load_data():
    sequences = []
    labels = []
    print(">>> 데이터 로딩 및 증강 시작...")
    
    total_original = 0
    total_augmented = 0

    for label_idx, action in enumerate(CLASSES):
        action_path = os.path.join(DATA_PATH, action)
        if not os.path.exists(action_path):
            print(f"경고: {action_path} 폴더가 없습니다.")
            continue
            
        files = os.listdir(action_path)
        seq_ids = set([f.split('_')[0] for f in files if 'seq' in f])
        
        print(f"클래스 '{action}': 원본 {len(seq_ids)}개 시퀀스 발견")

        for seq_id in seq_ids:
            window = []
            is_valid = True
            
            # 0~89번 프레임 로드
            for frame_num in range(SEQUENCE_LENGTH):
                file_name = f"{seq_id}_{frame_num}.jpg"
                file_path = os.path.join(action_path, file_name)
                
                if not os.path.exists(file_path):
                    is_valid = False
                    break
                
                img = cv2.imread(file_path)
                if img is None:
                    is_valid = False
                    break
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                img = img / 255.0 
                window.append(img)
            
            if is_valid and len(window) == SEQUENCE_LENGTH:
                # 1. 원본 데이터 추가
                sequences.append(window)
                labels.append(label_idx)
                total_original += 1
                
                # ---------------------------------------------------------
                # [데이터 증강 추가] 좌우 반전 (Horizontal Flip)
                # ---------------------------------------------------------
                # 모든 프레임을 좌우로 뒤집어 새로운 데이터로 만듭니다.
                # cv2.flip(img, 1) : 1은 좌우 반전 코드를 의미
                flipped_window = [cv2.flip(img, 1) for img in window]
                
                sequences.append(flipped_window)
                labels.append(label_idx)
                total_augmented += 1
                # ---------------------------------------------------------

    print(f"\n>>> 로딩 완료!")
    print(f"   - 원본 데이터: {total_original}개")
    print(f"   - 증강 데이터: {total_augmented}개 (좌우반전)")
    print(f"   - 총 데이터셋: {len(sequences)}개")
    
    return np.array(sequences), np.array(labels)

X, y = load_data()

if len(X) == 0:
    print("데이터가 부족합니다.")
    exit()

# 데이터 분리 (Train 80% / Val 20%)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTrain shape: {X_train.shape}")
print(f"Val shape: {X_val.shape}")

# --- [2. 모델 설계] ---
# MobileNetV2 + GRU 구조
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
base_model.trainable = False 

model = Sequential()
model.add(TimeDistributed(base_model, input_shape=(SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, 3)))
model.add(TimeDistributed(GlobalAveragePooling2D()))
model.add(GRU(64, return_sequences=False))
model.add(Dropout(0.5))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- [3. 모델 학습] ---
print("\n>>> 학습 시작 (RTX 3060)...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,          
    batch_size=4        # 데이터가 늘었으므로 메모리가 부족하면 2로 줄이세요
)

model.save('kiosk_vad_model_v2_aug.h5')
print("\n>>> 모델 저장 완료: kiosk_vad_model_v2_aug.h5")

# --- [4. 결과 시각화] ---

# (1) 학습 곡선 그래프
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
plt.title('Accuracy Improvement')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
plt.title('Loss Reduction')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_graph_aug.png') 
plt.show()

# (2) 오차 행렬 (Confusion Matrix)
print("\n>>> 모델 평가 중...")
y_pred_prob = model.predict(X_val)
y_pred = (y_pred_prob > 0.5).astype(int)

cm = confusion_matrix(y_val, y_pred)
print("\n[Confusion Matrix]")
print(cm)
print("\n[Classification Report]")
print(classification_report(y_val, y_pred, target_names=CLASSES))

try:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix (Augmented)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix_aug.png')
    plt.show()
except:
    print("Seaborn 라이브러리가 없어 히트맵을 건너뜁니다.")