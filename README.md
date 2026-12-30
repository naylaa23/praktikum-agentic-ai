# Teman Qalamku — Agentic RAG (VS Code)

Folder ini berisi versi Python standalone dari chatbot **Teman Qalamku** (RAG + Agentic AI 2 mode: Pengunjung & Orang Tua Login) tanpa ketergantungan Google Colab.

## Isi File
- `qalamku_agentic_rag.py` — kode utama RAG, query rewrite, tools (`cari_jawaban`, `minta_login`, `cek_progres`), agent loop Gemini, memori sesi, dan demo 4 layar mockup + guardrail.
- `requirements.txt` — daftar library Python yang dibutuhkan.
- `.env.example` — template konfigurasi API key, model Gemini, dan lokasi file CSV.

## Cara Menjalankan di VS Code
1. Salin file **`dataset qalamku.csv`** dari Google Drive ke dalam folder ini (atau sesuaikan `CSV_PATH` di `.env`).
2. Salin `.env.example` menjadi `.env`, lalu isi `GOOGLE_API_KEY` kamu.
3. Buka terminal VS Code di folder ini, lalu jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python qalamku_agentic_rag.py
```

## Catatan
- Jika `gemini-3.5-flash-lite` kurang konsisten saat memanggil 2 tool sekaligus, ubah `MODEL_GEMINI` di `.env` menjadi `gemini-2.5-flash` atau `gemini-3.5-flash`.
- `DATA_ORANG_TUA` di dalam kode hanya simulasi untuk pengujian lokal. Saat disambung ke web asli, ganti isi `_eksekusi_cek_progres()` dengan query ke database/API backend.
