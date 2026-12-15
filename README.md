# Student Performance Intelligence

Aplikasi Streamlit untuk analisis Student Performance Mathematics dari UCI Machine Learning Repository.

## Anggota Kelompok
1. Tantri Pramudita — 241011402325
2. Muhamad Adriansyah — 241011401865
3. Andika Mas Pangestu — 241011403227

## Dataset dan target
- File: `data/student-mat.csv`
- Dataset asli memiliki 395 baris dan 33 atribut.
- Target numerik: `G3` (nilai akhir, skala 0–20).
- Target klasifikasi turunan: `G3_category`.
- Definisi operasional: G3 >= 10 = Mencapai batas; G3 < 10 = Belum mencapai batas.
- Batas tersebut merupakan definisi eksperimen kelompok, bukan standar kelulusan resmi.

## Menu aplikasi
1. Home
2. Dataset Overview
3. EDA
4. Preprocessing & PCA
5. PCA Experiment (perbandingan tanpa PCA dan dengan PCA)
6. Classification: SVM, Decision Tree berbasis entropy, Random Forest, Gaussian Naive Bayes
7. Regression: Linear Regression dan Random Forest Regressor
8. K-Means Clustering
9. Prediction

## Catatan metodologi penting
- Split data dilakukan sebelum pipeline preprocessing pada eksperimen supervised.
- Imputasi, One-Hot Encoding, StandardScaler, dan PCA (pada eksperimen PCA) dipelajari dari data training di dalam pipeline.
- Split klasifikasi menggunakan stratifikasi, test size 20%, random state 42.
- G1 dan G2 adalah nilai periode sebelumnya; aplikasi menyediakan opsi untuk mengikutsertakan atau mengeluarkannya.
- Decision Tree menggunakan `criterion="entropy"`, yaitu pohon berbasis entropy/information gain. Ini bukan implementasi C4.5 lengkap karena C4.5 menggunakan Gain Ratio. Jangan menyebutnya implementasi C4.5 persis.
- PCA Experiment menggunakan `PCA(n_components=0.95)` untuk mempertahankan sekurang-kurangnya 95% cumulative explained variance pada data training.
- PCA dua komponen pada halaman Preprocessing adalah visualisasi eksploratif, bukan hasil evaluasi performa model.
- Silhouette Score yang rendah menunjukkan pemisahan cluster relatif lemah dan harus diinterpretasikan secara hati-hati.

## Menjalankan secara lokal
Gunakan Python 3.10 atau 3.11 bila memungkinkan.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install:
```bash
pip install -r requirements.txt
```

Run:
```bash
streamlit run app.py
```

## Deployment
1. Upload isi folder project ke repository GitHub.
2. Buka https://share.streamlit.io/
3. Hubungkan GitHub dan pilih repository.
4. Main file path: `app.py`.
5. Klik Deploy.
