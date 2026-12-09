# Prediksi Konsumsi Energi Peralatan Rumah Tangga (UAS PPD)

Aplikasi web berbasis Streamlit untuk deployment model **Random Forest Regressor** yang memprediksi konsumsi energi peralatan rumah tangga (`Appliances`, dalam satuan **Wh** per 10 menit) dari 27 fitur sensor ruangan, cuaca luar, dan waktu.

## Struktur Folder

```text
UAS_PPD/
├── .streamlit/
│   └── config.toml            # Konfigurasi tema light-first Streamlit
├── .gitignore                 # Abaikan cache, venv, dan file notebook besar
├── app.py                     # Aplikasi utama Streamlit (UI + inference)
├── energy_model_uas.joblib    # Model Random Forest terlatih dari Colab
├── feature_names_uas.joblib   # Urutan 27 nama fitur saat training
├── requirements.txt           # Daftar library untuk lokal & Streamlit Cloud
└── README.md
```

## Menjalankan Secara Lokal

1. Pastikan file `energy_model_uas.joblib` dan `feature_names_uas.joblib` berada di folder root proyek (`UAS_PPD/`).
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
4. Buka URL lokal yang tampil di terminal (umumnya `http://localhost:8501`).

## Deployment ke Streamlit Community Cloud

1. Pastikan seluruh file di atas (termasuk `energy_model_uas.joblib` dan `feature_names_uas.joblib` dengan ukuran file < 100 MB per file untuk GitHub) sudah di-push ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repository `javian67/UAS_PPD`, branch `main`, dan main file path `app.py`, lalu klik **Deploy**.
