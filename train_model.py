
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# 1. MEMBACA DATASET
print("Membaca data...")
df = pd.read_csv('diabetes.csv')

# 2. PEMBERSIHAN DATA (PREPROCESSING)
# Kolom di bawah ini tidak logis jika bernilai 0 (manusia hidup tidak mungkin memiliki tekanan darah atau BMI 0)
kolom_nol = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# Mengganti nilai 0 dengan NaN (Not a Number) agar bisa diisi dengan nilai Median
for kolom in kolom_nol:
    df[kolom] = df[kolom].replace(0, np.nan)
    df[kolom] = df[kolom].fillna(df[kolom].median())

# 3. MEMISAHKAN FITUR DAN TARGET
# X adalah data medis (Fitur), y adalah status Diabetes (Target/Outcome)
X = df.drop(columns=['Outcome'])
y = df['Outcome']

# 4. MEMBAGI DATA MENJADI TRAIN & TEST (80% Latih, 20% Uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. STANDARISASI FITUR (SCALING)
# Karena rentang nilai Insulin (bisa ratusan) berbeda jauh dengan BMI (puluhan), kita samakan skalanya
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. MEMBUAT DAN MELATIH MODEL (KLASIFIKASI RANDOM FOREST)
print("Melatih model Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 7. EVALUASI MODEL
y_pred = model.predict(X_test_scaled)
akurasi = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model: {akurasi * 100:.2f}%")
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))

# 8. MENYIMPAN MODEL DAN SCALER KEDALAM FILE PICKLE (.pkl)
# Kita harus menyimpan scaler juga agar input di Streamlit nanti diskalakan dengan cara yang sama
with open('model_diabetes.pkl', 'wb') as file_model:
    pickle.dump(model, file_model)

with open('scaler_diabetes.pkl', 'wb') as file_scaler:
    pickle.dump(scaler, file_scaler)

print("\nModel dan Scaler berhasil disimpan!")

