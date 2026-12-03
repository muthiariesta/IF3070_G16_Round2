# Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial

Implementasi Algoritma Supervised Learning untuk Deteksi Situs Phishing dan Prediksi Rating Pemain Sepak Bola

## Deskripsi

Repositori ini berisi pengerjaan Tugas Besar 2 mata kuliah IF3070 Dasar Inteligensi Artifisial oleh Kelompok 16 (Round2). Terdapat dua persoalan yang diselesaikan. Persoalan pertama adalah klasifikasi biner untuk menentukan apakah sebuah situs merupakan phishing atau aman berdasarkan karakteristik URL, teks, dan konten halaman. Persoalan kedua adalah regresi untuk memprediksi rating keseluruhan pemain sepak bola berdasarkan atribut profil, teknis, fisik, dan kiper.

Seluruh algoritma diimplementasikan from scratch menggunakan NumPy, kemudian dibandingkan dengan implementasi scikit-learn sebagai pembanding. Algoritma yang dikerjakan meliputi C4.5, Logistic Regression, Naive Bayes untuk persoalan klasifikasi, serta Linear Regression untuk persoalan regresi. Pengerjaan mengikuti alur CRISP-DM mulai dari pemahaman data, persiapan data, pemodelan, hingga evaluasi.

## Struktur Repositori

Kode algoritma disimpan sebagai modul Python terpisah di dalam folder `src`, lalu diimpor ke notebook pengerjaan. Pemisahan ini dilakukan agar satu implementasi dapat digunakan oleh kedua notebook tanpa penulisan ulang.

```
IF3070_G16_Round2/
│
├── data/
│   ├── klasifikasi/
│   │   ├── train.csv
│   │   └── test.csv
│   └── regresi/
│       ├── train.csv
│       └── test.csv
│
├── src/
│   ├── klasifikasi.ipynb          Notebook pengerjaan persoalan klasifikasi
│   ├── regresi.ipynb              Notebook pengerjaan persoalan regresi
│   ├── base_model.py              Kelas dasar model, menyediakan fit, predict, save, load
│   ├── pipeline.py                Pembagian data dan kerangka pipeline persiapan data
│   ├── metrics.py                 Metrik klasifikasi dan regresi
│   ├── evaluasi.py                Validasi silang, pencarian hyperparameter, plot regresi
│   ├── feature_selection.py       Penyaring korelasi, seleksi Lasso, dan PCA
│   ├── preprocessing_klasifikasi.py
│   ├── preprocessing_logreg.py
│   ├── preprocessing_regresi.py
│   ├── c45.py                     Implementasi C4.5
│   ├── logistic_regression.py     Implementasi Logistic Regression
│   ├── naive_bayes.py             Implementasi Naive Bayes
│   ├── linear_regression.py       Implementasi Linear Regression
│   └── tan.py                     Implementasi Tree-Augmented Naive Bayes
│
├── output/
│   ├── eda_klasifikasi/           Gambar hasil eksplorasi data klasifikasi
│   ├── eda_regresi/               Gambar hasil eksplorasi data regresi
│   ├── fs_pca_klasifikasi/        Gambar seleksi fitur dan PCA klasifikasi
│   ├── fs_pca_regresi/            Gambar seleksi fitur dan PCA regresi
│   ├── dtl_klasifikasi/           Gambar percabangan pohon C4.5
│   ├── eval_klasifikasi/          Gambar perbandingan dan evaluasi model klasifikasi
│   ├── eval_regresi/              Gambar perbandingan dan evaluasi model regresi
│   ├── error_analysis_regresi/    Gambar analisis galat regresi
│   ├── model_klasifikasi/         Berkas model klasifikasi yang disimpan
│   ├── model_regresi/             Berkas model regresi yang disimpan
│   ├── submission_klasifikasi.csv
│   ├── submission_klasifikasi_c45.csv
│   ├── submission_klasifikasi_nb.csv
│   └── submission_regresi.csv
│
├── docs/                          Laporan tugas besar dalam format PDF
├── requirements.txt
└── README.md
```

## Pustaka yang Digunakan

| Kategori | Pustaka | Keterangan |
|---|---|---|
| Perhitungan numerik | `numpy` | Operasi matriks dan vektor pada seluruh implementasi from scratch |
| Pengolahan data | `pandas` | Pembacaan berkas, manipulasi tabel, dan penyusunan berkas submisi |
| Visualisasi | `matplotlib`, `seaborn` | Grafik eksplorasi data, perbandingan model, dan analisis galat |
| Pembanding dan utilitas | `scikit-learn` | Model pembanding, pembagian data, validasi silang berstrata, dan metrik ROC AUC |
| Lingkungan kerja | `jupyter` | Menjalankan notebook pengerjaan |

Implementasi from scratch hanya menggunakan NumPy untuk perhitungan matematis. Scikit-learn dipakai sebagai pembanding hasil dan untuk beberapa utilitas pada tahap persiapan data.

## Cara Menjalankan

### 1. Mengunduh repositori

```bash
git clone https://github.com/muthiariesta/IF3070_G16_Round2.git
cd IF3070_G16_Round2
```

### 2. Menyiapkan lingkungan

Disarankan membuat lingkungan virtual terlebih dahulu agar versi pustaka tidak bercampur dengan proyek lain.

```bash
python -m venv venv
venv\Scripts\activate
```

Pada sistem operasi Linux atau macOS, perintah aktivasinya adalah `source venv/bin/activate`.

### 3. Memasang dependensi

```bash
pip install -r requirements.txt
```

### 4. Menjalankan notebook

```bash
jupyter notebook
```

Buka `src/klasifikasi.ipynb` untuk persoalan klasifikasi atau `src/regresi.ipynb` untuk persoalan regresi, lalu jalankan seluruh sel secara berurutan melalui menu Kernel, Restart Kernel and Run All Cells.

Kedua notebook membaca data melalui jalur relatif dari folder `src`, sehingga notebook harus dijalankan dari lokasi aslinya. Seluruh gambar dan berkas submisi akan tersimpan ke folder `output`.

### 5. Catatan reproduktibilitas

Nilai pengacak dikunci pada angka 42 di seluruh tahap yang melibatkan keacakan, yaitu pembagian data, validasi silang, dan pelatihan model. Dengan pengaturan ini, notebook akan menghasilkan nilai yang sama setiap kali dijalankan ulang, termasuk berkas submisi Kaggle.

## Pembagian Tugas

Pembagian disusun agar setiap anggota memegang satu potongan dari empat fase inti CRISP-DM, yaitu Data Understanding, Data Preparation, Modeling, dan Evaluation, ditambah satu tugas pendukung.

| NIM | Nama | Kontribusi |
|---|---|---|
| 18224018 | Zhafira Kayla Nafisa | Eksplorasi data klasifikasi, seleksi fitur dan PCA klasifikasi, implementasi C4.5 from scratch, improvements berupa tuning, pemangkasan pohon, dan validasi silang, submisi Kaggle klasifikasi, serta bonus visualisasi percabangan pohon |
| 18224045 | Muthia Ariesta Anggraeni | Pemeriksaan kualitas data regresi, split dan pipeline, skenario pemodelan yang mencakup kelas dasar model, metrik, validasi silang, penyimpanan model, dan perbandingan dengan scikit-learn, evaluasi regresi, integrasi, README, dan release, serta bonus optimasi Tree-Augmented Naive Bayes |
| 18224054 | Kayla Fiyaza Nawal Zaghbi | Deskripsi data regresi, pembersihan, encoding, dan penskalaan data regresi, implementasi Linear Regression from scratch, analisis galat regresi, serta submisi Kaggle regresi |
| 18224056 | Nabilla Eka Putri Sunarto | Eksplorasi data regresi, seleksi fitur dan PCA regresi, implementasi Logistic Regression from scratch, evaluasi antarmodel klasifikasi, penyusunan referensi, kontribusi, dan form penggunaan generative AI, serta bonus cost-sensitive classification |
| 18224121 | Aisyah Az Zahra | Deskripsi dan pemeriksaan kualitas data klasifikasi, pembersihan dan diskretisasi data klasifikasi, implementasi Naive Bayes from scratch, analisis galat klasifikasi, serta penyusunan latar belakang dan kompilasi laporan |
