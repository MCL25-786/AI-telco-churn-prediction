# Panduan Publish: GitHub → Streamlit → Medium

Urutan yang disarankan: **GitHub dulu**, lalu Streamlit (butuh repo GitHub), terakhir Medium (butuh link keduanya).

## 0. Uji lokal dulu (5 menit, sangat disarankan)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Klik semua halaman di sidebar, lalu coba **Prediksi Churn** (isi formulir → tekan *Prediksi*). Kalau ada error, jangan lanjut deploy; kabari saya dengan pesan error-nya.

## 1. GitHub
1. Buat akun/login di https://github.com → **New repository**. Nama contoh: `AI-telco-churn-prediction`. Pilih **Public**. Centang *Add a README* **jangan** (README sudah ada di folder ini).
2. Di halaman repo kosong klik **uploading an existing file**, lalu seret **seluruh isi folder proyek** (`app.py`, `model_utils.py`, `requirements.txt`, `README.md`, folder `data`, `notebooks`, `report`, `figures`, `docs`, `.streamlit`). Struktur folder harus tetap, terutama `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` karena app membacanya.
   - Folder `.streamlit` bersifat tersembunyi; kalau tidak ikut terseret, tidak masalah (hanya tema).
   - Kalau drag-and-drop folder tidak jalan di browsermu, pakai GitHub Desktop atau `git push`.
3. Klik **Commit changes**.
4. Buka `README.md` di GitHub → ikon pensil → ganti `ISI_LINK_STREAMLIT_DI_SINI` dan `ISI_LINK_MEDIUM_DI_SINI` setelah link-nya ada.

## 2. Streamlit Community Cloud
1. Buka https://share.streamlit.io → login dengan akun GitHub tadi (izinkan akses repo).
2. **Create app** → *Deploy a public app from GitHub*.
3. Isi: Repository = repo kalian, Branch = `main`, **Main file path = `app.py`**. (Opsional: ubah *App URL* agar rapi.)
4. **Deploy**. Build pertama 2–5 menit. Salin URL `https://....streamlit.app`.
5. Aplikasi gratis akan "tertidur" jika lama tidak dibuka; tinggal klik tombol *wake up*. **Buka sekali sebelum dikumpulkan/presentasi.**

**Masalah umum**
| Gejala | Penyebab / solusi |
|---|---|
| `ModuleNotFoundError` | `requirements.txt` tidak ada di root repo atau nama salah. |
| `FileNotFoundError ... .csv` | Folder `data/` tidak terunggah atau nama file berubah. |
| Error versi library | Di Streamlit Cloud: *Manage app → Settings → Python version*, coba 3.11 atau 3.12. |
| App lambat saat pertama dibuka | Normal: model dilatih ulang (± beberapa detik) lalu di-cache. |

## 3. Medium
1. Buka https://medium.com → **Write**.
2. Salin isi `docs/Medium_Artikel_Churn_Telco.md`. Medium tidak menampilkan markdown mentah, jadi: ketik judul, lalu untuk sub-judul pilih teks → ikon **T** (Heading). Tabel tidak didukung penuh; **ubah tabel hasil menjadi gambar** (screenshot) atau tulis sebagai daftar.
3. Unggah gambar dari folder `figures/` pada posisi yang ditandai `[Unggah ...]`, tambah **screenshot halaman Prediksi Churn** dari aplikasi yang sudah live.
4. Ganti `[LINK_STREAMLIT]` dan `[LINK_GITHUB]` dengan tautan asli (teks → ikon link).
5. Pilih 5 tag, misalnya: `Machine Learning`, `Data Science`, `Streamlit`, `Churn Prediction`, `Python`. **Publish**.
6. Salin URL artikel ke `README.md` GitHub.

## 4. Checklist sebelum dikumpulkan
- [ ] `streamlit run app.py` jalan di komputer sendiri tanpa error
- [ ] Repo GitHub **Public** dan berisi semua folder
- [ ] Link Streamlit membuka aplikasi (halaman Prediksi bisa dipakai)
- [ ] Artikel Medium sudah publish (bukan draft) dan link-nya bisa dibuka tanpa login
- [ ] `README.md` berisi tiga link yang benar
- [ ] Teks pada halaman *Tentang Proyek* di `app.py` ("Repositori dan artikel") diisi link GitHub + Medium
- [ ] Notebook sudah dicoba `Restart & Run All` di Jupyter
- [ ] Semua anggota paham isi laporan, kode, dan artikel
