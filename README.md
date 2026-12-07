[README (1).md](https://github.com/user-attachments/files/35959898/README.1.md)
# 📡 Prediksi Customer Churn Telekomunikasi

Proyek **Kecerdasan Buatan**: memprediksi pelanggan perusahaan telekomunikasi yang berisiko berhenti berlangganan (*churn*) memakai **Logistic Regression** (baseline) dan **Random Forest** (pembanding), lengkap dengan aplikasi web interaktif **Streamlit**.

| | |
|---|---|
| 🌐 **Aplikasi (Streamlit)** | `https://ai-telco-churn-prediction.streamlit.app` |
| 📝 **Artikel (Medium)** | `https://medium.com/@marcellchristian25/memprediksi-customer-churn-telekomunikasi-dengan-machine-learning-dan-streamlit-a0612611e498` |
| 📄 **Laporan lengkap** | [`report/Laporan_Prediksi_Churn_Telco.pdf`](report/Laporan_Prediksi_Churn_Telco.pdf) |
| 📓 **Notebook** | [`notebooks/Prediksi_Churn_Telco.ipynb`](notebooks/Prediksi_Churn_Telco.ipynb) |

**Kelompok**
- Nicholas Reiner Yorian (32250109)
- Marcell Christian Dharmawan (32250130)

## Latar belakang
Mempertahankan pelanggan lama jauh lebih murah daripada mencari pelanggan baru. Model prediksi churn membantu tim pemasaran menawarkan program retensi secara tertarget. Kelas positif adalah **churn**, sehingga metrik utama adalah recall, F1, dan PR-AUC kelas churn, bukan akurasi (baseline naif "semua bertahan" sudah 73,5%).

## Dataset
*Telco Customer Churn* (IBM Sample Data Sets, [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)): 7.043 pelanggan, 21 kolom (3 numerik, 16 kategorik, 1 identitas, 1 target). Churn = 26,5%.

## Alur dan hasil
1. **Prapemrosesan** – `TotalCharges` kosong (11 pelanggan baru, tenure 0) diisi 0; kategori "No internet/phone service" digabung ke "No"; one-hot encoding + standardisasi di dalam `Pipeline` (tanpa data leakage); split 80:20 *stratified*.
2. **EDA** – churn jauh lebih tinggi pada kontrak bulanan (42,7% vs 2,9% pada kontrak 2 tahun), tenure pendek (52,2% pada 0–6 bulan), fiber optic (42,1%), dan electronic check (45,7%).
3. **Imbalance** – `class_weight="balanced"` dibandingkan dengan *random oversampling* (hanya pada data latih per fold); hasilnya setara/lebih baik, sehingga dipilih class weight.
4. **Tuning** – 5-fold stratified CV dengan optimasi PR-AUC; threshold keputusan dioptimalkan dari prediksi out-of-fold.

**Hasil pada data uji (1.409 pelanggan, 374 churn):**

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0,60 | 0,538 | 0,703 | 0,610 | 0,842 | 0,634 |
| Random Forest (pembanding) | 0,56 | 0,559 | 0,738 | **0,636** | 0,846 | **0,657** |

Random Forest sedikit unggul, tetapi selisihnya kecil dan hanya sebagian signifikan menurut bootstrap. Detail lengkap ada di laporan PDF.

![Evaluasi model](figures/07_evaluasi_model.png)

## Fitur aplikasi Streamlit
- **Beranda** – ringkasan proyek dan temuan utama.
- **Eksplorasi Data** – grafik interaktif churn menurut fitur kategorik/numerik.
- **Prediksi Churn** – formulir profil pelanggan → peluang churn, keputusan, faktor penyebab, dan saran retensi.
- **Evaluasi Model** – metrik, matriks konfusi, kurva ROC/PR, dan feature importance.
- **Tentang Proyek** – metodologi dan keterbatasan.

## Struktur repositori
```
├── app.py                  # aplikasi Streamlit
├── model_utils.py          # prapemrosesan, pelatihan, evaluasi
├── requirements.txt
├── data/                   # dataset Telco Customer Churn (CSV)
├── notebooks/              # notebook lengkap (EDA, tuning, evaluasi)
├── report/                 # laporan PDF
├── figures/                # gambar hasil notebook
└── .streamlit/config.toml
```

## Menjalankan secara lokal
```bash
git clone <URL_REPO_KALIAN>
cd <NAMA_REPO>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Model dilatih ulang dari file CSV saat aplikasi pertama dibuka (± beberapa detik), sehingga tidak ada file model `.pkl` yang bergantung pada versi library.

## Deploy ke Streamlit Community Cloud
1. Unggah seluruh isi folder ini ke repositori GitHub (publik).
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app / New app**.
3. Pilih repositori dan branch (`main`), isi **Main file path** dengan `app.py`, lalu **Deploy**.

## Keterbatasan
- Kinerja moderat (PR-AUC ≈ 0,66); sekitar 44–46% pelanggan yang ditandai berisiko sebenarnya tidak churn.
- Data satu periode dari satu perusahaan (sampel IBM); generalisasi ke pasar lain belum teruji.
- Faktor yang ditampilkan adalah asosiasi, bukan sebab-akibat; threshold berbasis F1 tidak memperhitungkan biaya retensi nyata.
- Aplikasi ini untuk pembelajaran, bukan sistem keputusan produksi.

## Referensi
- IBM Sample Data Sets. *Telco Customer Churn*. Kaggle.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
- Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE* 10(3).
