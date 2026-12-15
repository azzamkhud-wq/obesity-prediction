# Obesity Prediction — Random Forest Prototype

## Isi proyek
- `app.py`: antarmuka website Streamlit.
- `train_model.py`: mengunduh dataset UCI, melatih Random Forest, mengevaluasi model, dan menyimpan model.
- `requirements.txt`: daftar pustaka Python.

## Cara menjalankan (Windows / macOS / Linux)
1. Instal Python 3.10 atau lebih baru.
2. Ekstrak ZIP ini.
3. Buka Terminal / Command Prompt di folder proyek.
4. Buat virtual environment (disarankan):
   - Windows: `python -m venv .venv` lalu `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` lalu `source .venv/bin/activate`
5. Instal pustaka: `pip install -r requirements.txt`
6. Latih model dan unduh dataset: `python train_model.py`
7. Jalankan website: `streamlit run app.py`
8. Browser akan membuka alamat lokal, biasanya `http://localhost:8501`.

Koneksi internet diperlukan saat langkah 6 untuk mengambil dataset dari UCI.

## Dataset dan metode
Dataset: UCI Machine Learning Repository, *Estimation of Obesity Levels Based on Eating Habits and Physical Condition*.
- DOI: https://doi.org/10.24432/C5H31Z
- UCI: https://archive.ics.uci.edu/dataset/544
- 2.111 observasi; tujuh kelas target.
- Dataset berasal dari individu di Meksiko, Peru, dan Kolombia.
- Lisensi dataset: CC BY 4.0. Cantumkan atribusi jika digunakan.

Model demonstrasi memakai empat fitur: Gender, Age, Height, Weight. Target `NObeyesdad`.
Data dibagi secara stratified menjadi 80% latih dan 20% uji. Random Forest menggunakan 300 trees. Evaluasi menampilkan accuracy, macro F1, dan classification report.

## Keterbatasan ilmiah penting
1. Dataset bukan representasi populasi Indonesia.
2. Label target berkaitan erat dengan IMT dari tinggi dan berat badan. Model dapat mempelajari kembali aturan klasifikasi yang mendasari label, bukan memprediksi kejadian obesitas di masa depan.
3. Hasil tidak boleh digunakan untuk diagnosis, keputusan terapi, atau skrining klinis.
4. Angka confidence/probabilitas model bukan probabilitas klinis terkalibrasi.
5. Sebelum penelitian atau penggunaan klinis, perlu dataset lokal yang sesuai, definisi outcome yang jelas, validasi eksternal, dan penilaian etik.

## Catatan untuk pengembangan
Judul yang lebih akurat untuk model dengan dataset ini:
"Pengembangan Aplikasi Klasifikasi Tingkat Obesitas Berbasis Machine Learning Menggunakan Data Antropometri."
