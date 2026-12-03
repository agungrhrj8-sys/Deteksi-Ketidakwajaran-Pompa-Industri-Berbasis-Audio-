# PumpSense

Dashboard deteksi ketidakwajaran pompa industri berbasis audio. Aplikasi Python/Streamlit dengan navigasi kiri, tema industrial teal/navy dan UI bahasa Indonesia.

## Menjalankan di Windows
1. Pasang Python 3.11 atau 3.12 (centang Add Python to PATH).
2. Ekstrak ZIP. Klik dua kali `run.bat`, atau buka terminal dalam folder proyek:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Browser akan membuka localhost:8501. Untuk macOS/Linux gunakan `python3` bila diperlukan.

## Alur penggunaan
1. Buka Dataset. Pilih SNR 6 dB (default), 0 dB, atau -6 dB, jumlah 60 per kelas. Klik Unduh subset dataset. Internet diperlukan. Unduhan menggunakan HTTP Range, bukan seluruh ZIP. Jika gagal, unduh arsip resmi secara manual (beberapa GB) dan gunakan path ZIP lokal atau ekstrak rekaman ke folder berlabel normal dan abnormal. Path lokal merujuk pada komputer/server yang menjalankan Streamlit, bukan komputer pengunjung web.
2. Buka Pelatihan Model, pilih jumlah file, porsi uji, k, kemudian klik Latih model. Minimum 4 file valid unik per kelas; gunakan lebih banyak untuk evaluasi bermakna. File audio dibagi sebelum segmentasi; duplikat byte-identik dikeluarkan. ID mesin dapat muncul di kedua set, sehingga hasil bukan evaluasi generalisasi pada mesin yang belum pernah dilihat.
3. Buka Analisis Audio. Unggah WAV atau pilih rekaman dari set uji yang belum dipakai melatih model. Klik Jalankan analisis. Lihat skor, waveform, spektrum, spektrogram, tabel DWT, probabilitas frame dan ekspor CSV.
4. Buka Riwayat Pengujian untuk melihat, mencari dan mengekspor hasil.

## Algoritma
- WAV mono 16 kHz, minimal 1 detik, input maksimal 300 detik.
- Frame 1 detik, hop 0,5 detik.
- DWT db4 level 5, ekstensi symmetric. 6 subband A5, D5, D4, D3, D2, D1; energi relatif + log10 energi = 12 fitur. PyWavelets digunakan bila tersedia; tersedia fallback NumPy untuk lingkungan tanpa PyWavelets.
- StandardScaler dan distance-weighted K-NN (k default 5).
- Skor normal = 100 × rata-rata (1 − P(abnormal)). Normal ≥70, waspada ≥40 dan <70, indikasi anomali <40. Frame dianggap anomali jika P(abnormal) ≥0,5. Evaluasi file memakai ambang abnormal 0,5 sesuai kode sumber, berbeda dari tiga kategori skor operasional.
- Skor indikatif, bukan sertifikasi kesehatan pompa, diagnosis jenis kerusakan, atau estimasi usia pakai. Kinerja aktual bergantung pada dataset dan kondisi akuisisi.

Dataset resmi: https://zenodo.org/records/3384388 (MIMII Dataset). Dataset dan model terlatih tidak dibundel. Tidak ada metrik akurasi buatan.

## Deploy dari GitHub
Upload isi folder (termasuk `.streamlit/config.toml`, `app.py`, `engine.py`, `dataset.py`, `requirements.txt`) ke repository GitHub. Di Streamlit Community Cloud, buat aplikasi dari repository, pilih `app.py` sebagai entry point. Penyimpanan model/dataset/history berada di `data/` (atau variabel lingkungan `PUMPSENSE_DATA`), dan penyimpanan cloud dapat hilang ketika instance diganti. Aplikasi ini ditujukan untuk penggunaan satu workspace; jika dibuka untuk banyak pengguna, mereka berbagi model dan log yang tersimpan pada server. Jangan unggah data sensitif. Jangan memasukkan file joblib yang tidak dipercaya.

## Struktur
- `app.py`: dashboard Streamlit
- `engine.py`: preprocessing, ekstraksi, training, prediksi, persistensi
- `dataset.py`: sampling dataset dan impor ZIP
- `test_engine.py`: smoke test menggunakan WAV sintetis (bukan data pelatihan produksi)
- `run.bat`: launcher Windows

Jalankan smoke test dengan `python -m unittest test_engine.py` setelah memasang dependensi. Pengujian sintetis hanya memverifikasi alur program; tidak mengukur kinerja pada pompa industri nyata.
