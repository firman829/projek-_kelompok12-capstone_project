# Pengembangan Sistem Identifikasi Tanaman Obat Nusantara Berdasarkan Citra Daun dan Tanya Jawab Khasiat Menggunakan Retrieval-Augmented Generation

Proyek capstone ini terdiri dari tiga komponen terintegrasi:

1. **`pdf_manager/`** — Pengelola pengetahuan PDF (ekstraksi teks, tabel, OCR, gambar, snapshot halaman, dan penyimpanan vektor di `pdf_manager/chroma_db`).
2. **`backend/`** — API FastAPI untuk identifikasi citra daun & tanya jawab khasiat berbasis RAG (membaca langsung dari `pdf_manager/chroma_db` dan `pdf_manager/storage`) menggunakan model Ollama lokal **`lfm3-omni`**.
3. **`frontend/`** — Aplikasi Expo / React Native (**Ramu**) untuk memotret/mengunggah citra daun dan melakukan tanya jawab dengan kutipan sumber PDF serta kartu identifikasi tanaman.

---

## 1. Persiapan Model Ollama Lokal (`lfm3-omni`)

Pastikan Ollama terpasang dan berjalan, lalu unduh model `lfm3-omni`:

```powershell
ollama pull lfm3-omni
ollama list
```

---

## 2. Menjalankan `pdf_manager` (Opsional / Untuk Mengelola Dokumen PDF)

```powershell
cd pdf_manager
.\.venv312\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Buka `http://127.0.0.1:8000` untuk mengunggah atau menghapus dokumen PDF referensi tanaman obat Nusantara.

---

## 3. Menjalankan `backend` (RAG + Ollama `lfm3-omni`)

Buka terminal baru dari root proyek:

```powershell
cd backend
..\pdf_manager\.venv312\Scripts\python.exe run.py
```

Server berjalan di `http://127.0.0.1:8001` (dokumentasi API interaktif di `http://127.0.0.1:8001/docs`).
Konfigurasi dapat disesuaikan melalui `backend/.env`.
Gambar yang cocok dengan ilustrasi PDF terindeks dicocokkan langsung. Untuk foto lain, Ollama lokal menganalisis gambar dan membandingkannya dengan nama serta ciri fisik tanaman dari PDF yang sudah terindeks. Pastikan PDF ciri-ciri juga sudah masuk ke ChromaDB agar ciri pembanding tersedia.

---

## 4. Menjalankan `frontend` (Expo React Native)

Buka terminal baru:

```powershell
cd frontend
npx expo start
```

- Tekan `w` untuk membuka versi Web, atau pindai QR code menggunakan **Expo Go** di perangkat seluler.
- Status koneksi backend, model `lfm3-omni`, dan jumlah halaman PDF dapat dilihat/diatur dengan menekan pil status di kanan atas aplikasi.
