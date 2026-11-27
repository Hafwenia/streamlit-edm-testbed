# Educational Data Mining Testbed

Aplikasi Streamlit untuk eksperimen **klasifikasi tingkat kesulitan kursus (`Level`)** pada dataset kursus Coursera 2024. Dataset dimuat otomatis dari folder `data/`; pengguna juga dapat meng-upload CSV lain yang memiliki kolom `Level`.

Sumber dataset: [azrai99/coursera-course-dataset](https://huggingface.co/datasets/azrai99/coursera-course-dataset) (Hugging Face), file `coursera_course_2024.csv` (± 23 MB).

## Target

- Target tetap: `Level` (Beginner / Intermediate / Advanced), masalah **klasifikasi multikelas**.
- Aplikasi ini tidak mendukung regresi atau pemilihan target dinamis.

## Audit dataset

- 6.645 baris dan 14 kolom; tidak ada duplicate row.
- Target `Level`: 3.591 Beginner, 2.024 Intermediate, 252 Advanced, dan 778 missing (baris ini dikeluarkan dari modeling, sehingga tersisa 5.867 baris).
- Missing terbesar: `Satisfaction Rate` (4.447), `Schedule` (1.888), `num_reviews` (1.392).
- `enrolled` berisi 1.758 teks placeholder `Enrollment number not found`, dan `rating` berisi 1.436 `Rating not found`. Keduanya diperlakukan sebagai missing value.
- `Instructor` memiliki 2.536 kategori unik sehingga tidak dipakai sebagai predictor default.
- Target tidak seimbang (mayoritas ± 14,3 kali minoritas). Gunakan dropdown **Imbalance handling** (lihat di bawah).

## Fitur default

- Numerical: `enrolled`, `rating`, `num_reviews`, `Satisfaction Rate`, `content_count`, `schedule_total_hours`, `schedule_weeks`, `weekly_effort_hours`.
- Categorical: `Organization`, `content_type`.

`content_count` dan `content_type` diekstrak dari `Modules/Courses`; estimasi durasi dan effort diekstrak dari `Schedule`. Kolom teks bebas dan identitas (`Unnamed: 0`, `title`, `Description`, `Skills`, `URL`) tidak tersedia sebagai predictor.

## Cleaning dan preprocessing

- Teks placeholder dan nilai di luar rentang wajar diubah menjadi missing value.
- Train/test split dilakukan **sebelum** learned preprocessing, dengan stratifikasi pada `Level`.
- Numerical: median imputation lalu scaler pilihan (Standard / MinMax / Robust / None).
- Categorical: most-frequent imputation lalu `OneHotEncoder(handle_unknown="ignore")`.
- Preprocessing dan estimator digabung dalam satu scikit-learn `Pipeline`, termasuk saat cross-validation, sehingga tidak ada data leakage.

## Bagian aplikasi

1. **Overview** — kualitas data, missing values, distribusi target, dan profil kolom.
2. **EDA** — distribusi dan visualisasi interaktif (Plotly).
3. **Preprocessing** — preview split dan dokumentasi pipeline.
4. **Modeling** — pilih model dan jalankan eksperimen.
5. **Evaluation** — tabel perbandingan, confusion matrix, classification report, feature importance, dan **Experiment history**: setiap run dicatat (konfigurasi, model terbaik, F1, CV, recall per kelas) agar konfigurasi dapat dibandingkan, dengan detail semua model per run dan download CSV. Riwayat hanya tersimpan selama sesi browser; refresh atau restart server menghapusnya.
6. **Clustering** — segmentasi kursus dengan K-Means (lihat di bawah).

Model: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Gradient Boosting. Metrik: Accuracy, Precision/Recall/F1 Macro, dan CV F1 Macro (mean/std). **F1 Macro** adalah metrik utama.

### Imbalance handling

Dropdown di sidebar dengan empat pilihan:

- **None** (default): tanpa penanganan.
- **Class weight**: `class_weight="balanced"` untuk Logistic Regression, Decision Tree, dan Random Forest. KNN dan Gradient Boosting tidak mendukungnya; tabel hasil menandai model tersebut sebagai "None (class weight tidak didukung)".
- **SMOTE**: sampel sintetis kelas minoritas (`imblearn.over_sampling.SMOTE`, `k_neighbors=5`), dibuat setelah preprocessing.
- **Random oversampling**: menduplikasi sampel kelas minoritas (`RandomOverSampler`).

Resampler berada di dalam `imblearn.pipeline.Pipeline`, sehingga hanya diterapkan pada data training (termasuk tiap fold CV); data test tetap asli.

Hasil Random Forest pada split default (test 20%, seed 42, 5-fold):

| Strategi | Accuracy | F1 Macro | CV F1 | Recall Advanced |
|---|---|---|---|---|
| None | 0,679 | 0,489 | 0,473 | 0,12 |
| Class weight | 0,655 | 0,508 | 0,508 | 0,24 |
| SMOTE | 0,671 | 0,521 | 0,517 | 0,24 |
| Random oversampling | 0,681 | 0,529 | 0,502 | 0,26 |

Selisih antarstrategi (0,01–0,02) sebanding dengan variasi antar-fold CV, sehingga tidak ada strategi yang unggul secara jelas. SMOTE paling membantu Gradient Boosting (F1 Macro 0,409 → 0,468) tetapi menurunkan KNN (0,483 → 0,401).

## Clustering (K-Means)

Analisis unsupervised untuk mengelompokkan kursus berdasarkan kemiripan metadata. `Level` tidak dipakai saat clustering; hanya dipakai setelahnya untuk melihat komposisi level per klaster.

- Fitur default: `enrolled`, `rating`, `num_reviews`, `content_count`, `schedule_total_hours`, `weekly_effort_hours` (dapat diubah).
- Preprocessing: `log1p` untuk fitur count/durasi yang menceng, median imputation, lalu `StandardScaler`.
- Pemilihan k: inertia (elbow) dan silhouette untuk k = 2–8; slider memakai k dengan silhouette tertinggi sebagai default.
- Output: profil median per klaster, proyeksi PCA 2D, komposisi Level per klaster, dan CSV hasil penugasan klaster.

Dengan fitur default dan seed 42, silhouette tertinggi ada di k = 4 (0,293). Nilai ini menandakan klaster saling tumpang tindih, sehingga klaster lebih tepat dibaca sebagai segmen deskriptif daripada kelompok yang terpisah tegas. Missing value pada `schedule_*` (32–37%) diisi median dan dapat memengaruhi keanggotaan klaster.

## Struktur project

```text
.
├── app.py
├── data/
│   └── coursera_course_2024.csv
├── modules/
│   ├── clustering.py
│   ├── data_processing.py
│   ├── history.py
│   ├── modeling.py
│   └── visualizations.py
├── experiments/
│   └── supplementary_experiments.py
├── results/              # keluaran eksperimen tambahan (CSV)
├── archive/              # versi lama, tidak dipakai aplikasi
├── test_pipeline.py
├── requirements.txt
└── README.md
```

Catatan: folder `archive/` berisi versi lain `data_processing.py` dan `modeling.py` (dengan dukungan regresi dan target dinamis) yang **tidak dipakai** aplikasi; yang dipakai adalah versi di `modules/`.

## Menjalankan aplikasi

Membutuhkan **Python 3.12 atau lebih baru** (hasil di artikel dibuat dengan Python 3.14) dan koneksi internet untuk instalasi library. `requirements.txt` mengunci versi library yang dipakai untuk artikel agar angka dapat direproduksi. Dataset sudah disertakan di `data/`, jadi tidak perlu diunduh terpisah.

1. Unduh repository (Code → Download ZIP) lalu ekstrak, atau `git clone`. Buka terminal di folder hasil ekstrak.
2. Buat virtual environment dan install library:

   macOS / Linux:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   Windows (Command Prompt / PowerShell):

   ```bat
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

   Browser akan terbuka otomatis; jika tidak, buka http://localhost:8501. Hentikan dengan `Ctrl + C` di terminal.

Saat membuka terminal baru, aktifkan kembali virtual environment (langkah `activate`) sebelum menjalankan perintah lain.

## Eksperimen tambahan (di luar dashboard)

```bash
python -m experiments.supplementary_experiments
```

Menghasilkan di `results/`: baseline `DummyClassifier` (`baseline.csv`), perbandingan fitur teks TF-IDF (`tfidf_comparison.csv`), repeated stratified 5×5-fold CV Random Forest untuk empat strategi imbalance dengan *corrected resampled t-test* Nadeau–Bengio (`repeated_cv_folds.csv`, `repeated_cv_summary.csv`), ablasi tanpa `Satisfaction Rate` (`ablation_satisfaction.csv`), dan feature importance Random Forest per strategi (`importance_none.csv`, `importance_class_weight.csv`, `importance_smote.csv`). Waktu jalan ± 3–5 menit. Folder `results/legacy/` berisi keluaran awal yang dibuat sebelum script ini ada; isinya tercakup oleh CSV experiment history dari dashboard dan oleh file di atas.

## Menjalankan test

```bash
python -m unittest test_pipeline -v
```
