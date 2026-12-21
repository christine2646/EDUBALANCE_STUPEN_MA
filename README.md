# EduBalance Surabaya

Sistem analisis ketimpangan pendidikan dan prediksi rasio murid-guru antar kecamatan di Kota Surabaya:
clustering K-Means, prediksi XGBoost 6 bulan ke depan (+ SHAP), asisten AI (RAG + tool calling), dan aplikasi Streamlit.

> Hasil adalah alat bantu analisis, bukan keputusan atau proyeksi resmi pemerintah. SHAP dan cluster tidak menunjukkan sebab-akibat.

## Struktur
```
EduBalance_Surabaya/
|-- data/raw/                  # CSV mentah (tidak diubah oleh kode)
|-- data/processed/            # data bersih + panel fitur (dibuat Notebook 1 dan 2)
|-- notebooks/                 # 01..04 (jalankan berurutan)
|-- models/{clustering,prediction,llm}/
|-- outputs/{clustering,prediction,llm}/
|-- app/                       # app.py, components/, utils/ (modul bersama ditulis oleh notebook)
|-- knowledge_base/            # dokumen RAG (auto_*.md + dokumen Anda)
|-- requirements.txt, .env.example, README.md
```

## Urutan menjalankan
1. `pip install -r requirements.txt` (disarankan di virtual environment).
2. Letakkan CSV mentah di `data/raw/` dengan nama `new-sekolah-murid-guru-dan-rasio-murid-guru-menurut-jenjang-pendidikan-per-kecamatan.csv`
   (atau set `EDUBALANCE_RAW_CSV`).
3. Buka Jupyter **dari folder `notebooks/`** dan jalankan berurutan:
   `01_clustering_modeling` -> `02_predictive_modeling` -> `03_llm_integration` -> `04_streamlit_deployment`.
   Notebook 1 menulis `app/utils/edu_common.py`, Notebook 2 menulis `edu_panel.py`, Notebook 3 menulis modul LLM/RAG/tools, Notebook 4 menulis aplikasi.
4. (Opsional) tambahkan dokumen kebijakan/referensi resmi Anda (PDF/DOCX/TXT/MD) ke `knowledge_base/`, lalu jalankan ulang sel indeks di Notebook 3.
5. Isi `.env` (salin dari `.env.example`) atau `st.secrets` dengan `LLM_PROVIDER`, `LLM_MODEL`, dan API key.
6. Jalankan aplikasi dari root proyek:
   ```
   streamlit run app/app.py
   ```

## Catatan data
* Kolom `*_rasio` pada CSV sumber memiliki format desimal yang tidak konsisten, sehingga rasio dihitung ulang = murid / guru.
* Data Juni 2022 memakai pemisah ribuan yang terbaca sebagai desimal; diperbaiki saat pembersihan.
* `ASEM ROWO` dan `ASEMROWO` dianggap satu kecamatan (kode BPS sama). Baris nol-semua dianggap data kosong.
* MI dan MTs tidak tersedia di sebagian kecamatan (bukan missing value).

## Konfigurasi LLM
Variabel (environment, `.env`, atau `st.secrets`): `LLM_PROVIDER` (`openai` atau `anthropic`), `LLM_MODEL`, `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`,
opsional `LLM_BASE_URL` (endpoint kompatibel OpenAI), `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_MAX_TOKENS_PARAM`, `EDUBALANCE_MAX_MESSAGES`.
Model harus mendukung tool/function calling. Tidak ada nama model bawaan agar tidak salah menebak.

## Peta (opsional)
Letakkan GeoJSON batas kecamatan di `data/raw/surabaya_kecamatan.geojson`; properti nama kecamatan dideteksi otomatis.

## Deployment
**Lokal / server sendiri**: langkah 1-6 di atas. Jalankan di belakang reverse proxy (HTTPS) bila dipublikasikan; jangan menaruh `.env` di repositori.

**Streamlit Community Cloud**
1. Dorong proyek ke repositori **termasuk artefak** (`models/`, `outputs/`, `data/processed/`, `knowledge_base/`, dan `data/raw/` bila diizinkan lisensi datanya). Aplikasi hanya inferensi dan membutuhkan artefak ini.
2. Main file: `app/app.py`. Dependensi dari `requirements.txt` (pertimbangkan menghapus paket yang tidak perlu saat runtime, mis. `jupyter`, agar build lebih ringan).
3. Isi Secrets (lihat `.streamlit/secrets.toml.example`). Jangan menaruh API key di kode.
4. Embedding RAG memakai `sentence-transformers` dan mengunduh model saat pertama kali pencarian; pastikan resource memadai atau ganti model embedding di `models/llm/rag_config.json` (lalu bangun ulang indeks di Notebook 3).

**Keamanan**: API key tidak ditampilkan di UI; input pengguna divalidasi (panjang/karakter); kegagalan LLM ditangani dengan pesan informatif; hasil tool dan teks dokumen diperlakukan sebagai data (bukan instruksi). Pertimbangkan autentikasi dan pembatasan laju bila aplikasi publik, karena setiap pertanyaan memakai kuota API Anda.

## Pemecahan masalah
* *Artefak belum tersedia*: jalankan Notebook 1-3 sesuai urutan; aplikasi menampilkan daftar berkas yang hilang.
* *ModuleNotFoundError edu_common*: jalankan Notebook 1 agar modul ditulis ke `app/utils/`.
* *LLM belum dikonfigurasi*: periksa `.env`/`st.secrets`; halaman Asisten AI menampilkan petunjuk.
* *Indeks RAG belum ada*: jalankan sel pembangunan indeks di Notebook 3 (tool data tetap berfungsi tanpa RAG).
