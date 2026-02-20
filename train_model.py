# ============================================
# Aircraft Predictive Maintenance System
# Training Script (Clean Version)
# ============================================

# 1️⃣ Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import os

# ============================================
# 2️⃣ Set Paths (Portable)
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "CMAPSSData")
MODEL_H5_PATH = os.path.join(BASE_DIR, "model.h5")

# ============================================
# 3️⃣ Load Dataset
# ============================================

train_df = pd.read_csv(
    os.path.join(DATA_PATH, "train_FD001.txt"),
    sep="\s+",
    header=None
)

test_df = pd.read_csv(
    os.path.join(DATA_PATH, "test_FD001.txt"),
    sep="\s+",
    header=None
)

# Column names (CMAPSS format)
cols = ['unit_number', 'time_in_cycles'] + \
       [f'op_setting_{i}' for i in range(1, 4)] + \
       [f'sensor_{i}' for i in range(1, 22)]

train_df.columns = cols
test_df.columns = cols

print("✅ Data Loaded Successfully")
print(train_df.head())

# ============================================
# 4️⃣ Preprocessing
# ============================================

scaler = MinMaxScaler()
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
train_df[sensor_cols] = scaler.fit_transform(train_df[sensor_cols])

# Remaining Useful Life (RUL)
train_df['RUL'] = train_df.groupby('unit_number')['time_in_cycles'].transform(max) - train_df['time_in_cycles']

# Binary Target (Failure within 30 cycles)
train_df['failure_within_w1'] = np.where(train_df['RUL'] <= 30, 1, 0)

# ============================================
# 5️⃣ Sequence Creation
# ============================================

def create_sequences(df, sequence_length=50):
    sequences, labels = [], []
    for unit in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit]
        for i in range(len(unit_data) - sequence_length):
            seq = unit_data[sensor_cols].iloc[i:i+sequence_length].values
            label = unit_data['failure_within_w1'].iloc[i+sequence_length]
            sequences.append(seq)
            labels.append(label)
    return np.array(sequences), np.array(labels)

sequence_length = 50
X, y = create_sequences(train_df, sequence_length)

print("✅ Sequence Data Created:", X.shape, y.shape)

# ============================================
# 6️⃣ Train-Test Split
# ============================================

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# 7️⃣ Build LSTM Model
# ============================================

features_dim = X_train.shape[2]

model = Sequential([
    LSTM(100, input_shape=(sequence_length, features_dim), return_sequences=True),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# ============================================
# 8️⃣ Train Model
# ============================================

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=(X_val, y_val),
    verbose=1
)

# ============================================
# 9️⃣ Evaluation
# ============================================

y_pred = (model.predict(X_val) > 0.5).astype("int32")

print("\n✅ Classification Report:")
print(classification_report(y_val, y_pred))

print("\n✅ Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# ============================================
# 🔟 Save Model
# ============================================

model.save(MODEL_H5_PATH)
print(f"✅ Model saved at: {MODEL_H5_PATH}")

# ============================================
# 11️⃣ Optional Visualization
# ============================================

plt.figure(figsize=(10, 5))
sns.lineplot(data=train_df, x='time_in_cycles', y='RUL', hue='unit_number', legend=False)
plt.title("Engine Degradation Trend")
plt.xlabel("Cycle")
plt.ylabel("Remaining Useful Life")
plt.show()

print("🎯 Training Complete! Model ready for Dashboard.")