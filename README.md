# Obesity Intelligence V4 — Local Session Edition

Aplikasi edukasi klasifikasi obesitas berbasis machine learning dengan desain Sage & Cream.

## Isi folder
- `app.py` — aplikasi Streamlit.
- `requirements.txt` — dependensi Python.
- `obesity_rf_model.joblib` — artefak model Random Forest yang sudah dimiliki project. Letakkan file ini sejajar dengan `app.py`.

## Menjalankan secara lokal
1. Pastikan Python 3.10+ terpasang.
2. Buka Terminal pada folder project.
3. Buat virtual environment (opsional tetapi disarankan):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
4. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
5. Pastikan `obesity_rf_model.joblib` berada di folder yang sama dengan `app.py`.
6. Jalankan:
   ```bash
   streamlit run app.py
   ```

## Deploy ke Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, dan `obesity_rf_model.joblib` ke repository GitHub.
2. Buat aplikasi baru di Streamlit Community Cloud dengan memilih repository dan file `app.py`.
3. Tidak perlu mengisi Streamlit Secrets untuk database.

## Penyimpanan dan privasi
- Versi ini **tidak menggunakan Supabase atau database terpusat**.
- Riwayat analisis disimpan sementara di `st.session_state` selama sesi aplikasi berlangsung.
- Riwayat dapat hilang ketika sesi berakhir atau aplikasi dimuat ulang.
- Data tidak dikumpulkan lintas pengguna dan Admin Dashboard terpusat belum tersedia.

## Catatan penggunaan
Aplikasi merupakan prototipe edukasi, bukan alat diagnosis atau pengganti konsultasi dokter/dietisien. Keluaran model bukan probabilitas klinis individual dan bukan prediksi kejadian obesitas di masa depan. Estimasi energi dan protein merupakan informasi umum, bukan resep diet individual.
