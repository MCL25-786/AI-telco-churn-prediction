# Memprediksi Customer Churn Telekomunikasi dengan Machine Learning dan Streamlit

*Oleh Nicholas Reiner Yorian dan Marcell Christian Dharmawan — Tugas Kecerdasan Buatan*

> **Catatan sebelum publish:** ganti semua teks bertanda `[...]` (tautan GitHub, Streamlit, dan screenshot). Gambar yang disarankan ada di folder `figures/` repositori.

---

## Mengapa churn penting?

Bayangkan sebuah perusahaan telekomunikasi dengan ribuan pelanggan. Setiap bulan sebagian dari mereka berhenti berlangganan. Fenomena ini disebut **customer churn**. Mencari pelanggan baru umumnya jauh lebih mahal daripada mempertahankan pelanggan lama, sehingga kemampuan *memprediksi siapa yang akan pergi* sangat berharga: tim pemasaran bisa menawarkan diskon, perpanjangan kontrak, atau paket layanan secara tertarget sebelum pelanggan benar-benar pergi.

Dalam proyek ini kami membangun model machine learning untuk memprediksi churn, lalu membungkusnya menjadi aplikasi web interaktif dengan **Streamlit**.

- 🌐 Aplikasi: `[LINK_STREAMLIT]`
- 💻 Kode: `[LINK_GITHUB]`

## Dataset

Kami memakai **Telco Customer Churn** (IBM Sample Data Sets, tersedia di Kaggle): data **7.043 pelanggan** sebuah perusahaan telekomunikasi dengan **21 kolom**, yaitu 3 fitur numerik (`tenure`, `MonthlyCharges`, `TotalCharges`), 16 fitur kategorik (demografi, layanan yang diambil, jenis kontrak, metode pembayaran), 1 kolom identitas, dan 1 target `Churn` (Yes/No).

Hanya **26,5%** pelanggan yang churn. Artinya data tidak seimbang, dan ini berpengaruh besar pada cara kami menilai model: menebak "semua pelanggan bertahan" saja sudah memberi akurasi **73,5%**, tetapi tidak menemukan satu pun pelanggan yang akan pergi. Karena itu kami berfokus pada **recall, F1, dan PR-AUC** untuk kelas churn, bukan akurasi.

## Prapemrosesan data

Beberapa hal yang kami temukan dan tangani:

- **`TotalCharges` terbaca sebagai teks.** Penyebabnya 11 baris berisi spasi kosong. Ternyata semuanya pelanggan baru dengan `tenure = 0` yang belum pernah ditagih, sehingga nilai yang logis adalah **0**, bukan median.
- **Kategori redundan.** "No internet service" dan "No phone service" digabung ke "No" karena informasinya sudah ada di kolom `InternetService` dan `PhoneService`.
- **Outlier:** tidak ada pada fitur numerik menurut aturan IQR, jadi tidak ada yang dibuang.
- **Encoding dan skala.** Fitur kategorik di-*one-hot encode*, fitur numerik distandardisasi.
- **Mencegah data leakage.** Data dipisah 80:20 (stratified) *sebelum* apa pun dipelajari dari data, dan semua langkah prapemrosesan dibungkus dalam `Pipeline` sehingga hanya "belajar" dari data latih, termasuk di dalam cross-validation.

## Apa yang ditemukan EDA?

![Churn menurut kontrak, internet, dan pembayaran](../figures/02_churn_kontrak_internet_bayar.png)
*`[Unggah figures/02_churn_kontrak_internet_bayar.png]`*

Beberapa pola yang paling mencolok:

- **Jenis kontrak adalah faktor terkuat.** Pelanggan kontrak bulanan churn **42,7%**, kontrak 1 tahun 11,1%, dan kontrak 2 tahun hanya **2,9%**.
- **Pelanggan baru paling rentan.** Churn **52,2%** pada 0–6 bulan pertama, turun menjadi **9,9%** pada pelanggan di atas 4 tahun.
- **Fiber optic** (42,1%) dan pembayaran **electronic check** (45,7%) jauh di atas rata-rata.
- Pelanggan **tanpa dukungan teknis** churn 31,2% dibanding 15,2% yang memilikinya.
- Fitur seperti `gender` hampir tidak berpengaruh.

Satu catatan penting: ini adalah **asosiasi, bukan sebab-akibat**. Fiber optic misalnya berkorelasi dengan tagihan tinggi dan kontrak bulanan, sehingga belum tentu fiber optic itu sendiri penyebab churn.

## Model: baseline vs pembanding

- **Baseline: Logistic Regression.** Sederhana, cepat, dan mudah dijelaskan lewat koefisien.
- **Pembanding: Random Forest.** Mampu menangkap hubungan non-linear dan interaksi antar fitur.

### Menangani data tidak seimbang
Sebelum tuning, kami membandingkan tiga strategi dengan 5-fold cross-validation: tanpa penanganan, `class_weight="balanced"`, dan *random oversampling* (dilakukan **hanya pada bagian latih di tiap fold**, supaya fold validasi tetap bersih). Temuan menarik: pada Logistic Regression recall naik dari 0,54 menjadi 0,80, tetapi **PR-AUC dan ROC-AUC tidak berubah**. Penanganan imbalance hanya menggeser titik operasi (lebih banyak churn terdeteksi, dengan precision lebih rendah), bukan membuat model lebih pandai memeringkat pelanggan berisiko. Karena `class_weight` sama baiknya dan lebih sederhana, kami memakainya.

### Tuning dan threshold
Hyperparameter di-*tuning* dengan `GridSearchCV` (5-fold, optimasi PR-AUC). Random Forest sangat diuntungkan: PR-AUC validasi naik dari 0,615 menjadi 0,664 setelah kedalaman pohon dibatasi dan ukuran daun diperbesar. Logistic Regression hampir tidak sensitif terhadap parameter `C`.

Setelah itu kami mencari **threshold keputusan** yang memaksimalkan F1 dari prediksi *out-of-fold* pada data latih (bukan dari data uji, supaya tidak bocor): 0,60 untuk Logistic Regression dan 0,56 untuk Random Forest.

## Hasil pada data uji

![Evaluasi model](../figures/07_evaluasi_model.png)
*`[Unggah figures/07_evaluasi_model.png]`*

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0,538 | 0,703 | 0,610 | 0,842 | 0,634 |
| Random Forest | 0,559 | 0,738 | **0,636** | 0,846 | **0,657** |

Random Forest **sedikit** lebih baik: ia menemukan 13 pelanggan churn lebih banyak (98 vs 111 terlewat). Namun kami menguji apakah selisih ini nyata dengan *bootstrap* 1.000 kali pada data uji: selisih PR-AUC (+0,023) dan F1 (+0,026) positif tetapi batas bawah selang kepercayaannya hampir menyentuh nol, dan selisih ROC-AUC tidak signifikan. Kesimpulan jujurnya: **keunggulan Random Forest nyata tetapi kecil**, sehingga Logistic Regression tetap pilihan wajar bila kita butuh model yang mudah dijelaskan.

Kedua model sepakat soal faktor pendorong utama: kontrak bulanan, tenure pendek, fiber optic, dan electronic check meningkatkan risiko, sedangkan kontrak 2 tahun dan tanpa layanan internet menurunkannya.

![Faktor penting](../figures/08_interpretasi_fitur.png)
*`[Unggah figures/08_interpretasi_fitur.png]`*

## Membuat aplikasi dengan Streamlit

Agar hasilnya bisa dicoba langsung, kami membuat aplikasi Streamlit dengan lima halaman:

1. **Beranda**: ringkasan dan temuan utama.
2. **Eksplorasi Data**: grafik churn menurut fitur yang dipilih.
3. **Prediksi Churn**: pengguna mengisi profil pelanggan, lalu aplikasi menampilkan peluang churn, keputusan berdasarkan threshold, faktor yang paling memengaruhi, dan saran tindakan retensi sederhana.
4. **Evaluasi Model**: metrik, matriks konfusi, kurva ROC/PR, dan feature importance.
5. **Tentang Proyek**: metodologi dan keterbatasan.

`[Sisipkan screenshot halaman Prediksi Churn dari aplikasi yang sudah di-deploy]`

Beberapa keputusan teknis: model **dilatih ulang dari file CSV saat aplikasi pertama kali dibuka** (hanya beberapa detik) alih-alih menyimpan file `.pkl`, sehingga aplikasi tidak rusak akibat beda versi scikit-learn di server. Aplikasi lalu di-*deploy* gratis lewat **Streamlit Community Cloud** yang terhubung langsung ke repositori GitHub.

## Keterbatasan

- **Kinerja moderat.** PR-AUC sekitar 0,66 dan precision 0,54–0,56: kira-kira 44–46% pelanggan yang ditandai berisiko sebenarnya tidak akan churn.
- **Threshold berbasis F1** memberi bobot sama pada precision dan recall. Dalam praktik, threshold ideal bergantung pada biaya retensi dan nilai pelanggan, yang tidak ada di dataset.
- **Satu periode, satu perusahaan** (data sampel IBM), tanpa dimensi waktu. Belum tentu berlaku di pasar lain.
- **Asosiasi bukan kausalitas**, dan beberapa fitur numerik saling berkorelasi kuat (`tenure` dengan `TotalCharges`, r ≈ 0,83), sehingga koefisien Logistic Regression harus dibaca hati-hati.
- Hanya dua algoritma dan grid pencarian kecil; gradient boosting dan rekayasa fitur belum dicoba.

## Penutup

Dari proyek ini kami belajar bahwa (1) metrik harus dipilih sesuai masalah, karena akurasi bisa menyesatkan pada data tidak seimbang; (2) menangani imbalance tidak selalu membuat model lebih pintar, kadang hanya menggeser trade-off; dan (3) model yang lebih kompleks belum tentu jauh lebih baik, sehingga perlu diuji dengan cara yang jujur.

Silakan coba aplikasinya di `[LINK_STREAMLIT]` dan baca kodenya di `[LINK_GITHUB]`.

**Referensi**
- IBM Sample Data Sets. *Telco Customer Churn*. Kaggle.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12.
- Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3).
