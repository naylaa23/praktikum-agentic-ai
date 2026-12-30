"""
Teman Qalamku - Agentic RAG Chatbot (Versi VS Code / Backend Python)
Diadaptasi dari notebook Colab: RAG_Langkah_demi_Langkah_Gemini_Colab_24090014.ipynb

Fitur utama:
1. RAG lebih akurat (embedding gabungan category + patterns + response).
2. Agentic RAG (self-check skor relevansi + query rewrite maks. 1x).
3. Dua mode dalam satu chatbot:
   - Mode Pengunjung (rag_guest): tools = [cari_jawaban, minta_login]
   - Mode Orang Tua Login (agent_parent): tools = [cek_progres, cari_jawaban]
4. Output terstruktur (dict/JSON) siap dikirim ke frontend web:
   mode, agen_bekerja, jawaban, show_login, kartu_progres, tombol_aksi.
5. Read-only safety & guardrail topik (Qalamku, Iqro, dan huruf hijaiyah).
"""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
MODEL_EMBEDDING = "paraphrase-multilingual-MiniLM-L12-v2"
MODEL_GEMINI = os.getenv("MODEL_GEMINI", "gemini-3.5-flash-lite")
CSV_PATH = os.getenv(
    "CSV_PATH",
    str(Path(__file__).resolve().parent / "dataset qalamku.csv"),
)

TOP_K = 4
THRESHOLD_RELEVAN = 0.45
MAX_ITERASI = 4


# ==============================================================================
# 2. SIMULASI DATABASE AKUN & PROGRES ANAK (READ-ONLY)
#    Catatan: hanya untuk pengujian lokal. Saat integrasi web, ganti dengan
#    query database/API asli dan hashing password yang aman (mis. bcrypt/argon2).
# ==============================================================================
DATA_ORANG_TUA: dict[str, dict[str, Any]] = {
    "ibu.aisyah@gmail.com": {
        "password_demo": "123456",
        "nama_orang_tua": "Ibu Aisyah",
        "anak": {
            "nama": "Aisyah",
            "iqro": 1,
            "halaman": 12,
            "total_halaman": 30,
            "huruf_sering_salah": ["ba", "ta"],
            "ringkasan": (
                "Huruf ba dan ta masih sering salah di kuis. "
                "Disarankan mengulang halaman 12."
            ),
        },
    }
}


class SesiChatbot:
    """Menyimpan status login dan memori percakapan untuk satu pengguna."""

    def __init__(self) -> None:
        self.is_logged_in: bool = False
        self.email: str | None = None
        self.nama_orang_tua: str | None = None
        self.riwayat: list[types.Content] = []

    def login(self, email: str, password: str) -> dict[str, Any]:
        email_bersih = email.strip().lower()
        akun = DATA_ORANG_TUA.get(email_bersih)
        if not akun or akun["password_demo"] != password:
            return {"berhasil": False, "pesan": "Email atau kata sandi salah."}

        self.is_logged_in = True
        self.email = email_bersih
        self.nama_orang_tua = akun["nama_orang_tua"]
        self.riwayat = []
        return {
            "berhasil": True,
            "pesan": f"Berhasil masuk. Halo, {self.nama_orang_tua}!",
        }

    def logout(self) -> dict[str, Any]:
        self.__init__()
        return {
            "berhasil": True,
            "pesan": "Berhasil keluar. Kembali ke mode pengunjung.",
        }


# ==============================================================================
# 3. ENGINE UTAMA: RAG + AGENTIC AI (TEMAN QALAMKU)
# ==============================================================================
class TemanQalamkuAgent:
    """Engine chatbot Teman Qalamku yang siap dipakai di CLI maupun FastAPI."""

    def __init__(
        self,
        csv_path: str = CSV_PATH,
        api_key: str | None = None,
        model_gemini: str = MODEL_GEMINI,
        model_embedding: str = MODEL_EMBEDDING,
    ) -> None:
        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "GOOGLE_API_KEY belum diatur. Buat file .env (lihat .env.example) "
                "atau set environment variable GOOGLE_API_KEY."
            )

        if not Path(csv_path).exists():
            raise FileNotFoundError(
                f"File dataset tidak ditemukan di: {csv_path}\n"
                "Taruh 'dataset qalamku.csv' di folder yang sama atau atur CSV_PATH di .env."
            )

        self.model_gemini = model_gemini
        self.client = genai.Client(api_key=key)

        print(f"Memuat dataset CSV: {csv_path}")
        self.df = pd.read_csv(csv_path, on_bad_lines="skip", sep=None, engine="python")

        print(f"Memuat model embedding: {model_embedding}")
        self.embedder = SentenceTransformer(model_embedding)

        print("Membangun vector database...")
        self.vector_db = self._bangun_vector_db(self.df)
        print(
            f"Siap! {len(self.vector_db['metadata'])} entri terindeks "
            f"dengan model LLM '{self.model_gemini}'."
        )

    # ------------------------------------------------------------------
    # Indexing RAG: gabungkan category + patterns + response
    # ------------------------------------------------------------------
    def _bangun_vector_db(self, dataframe: pd.DataFrame) -> dict[str, Any]:
        teks_index: list[str] = []
        metadata: list[dict[str, str]] = []

        for idx, row in dataframe.iterrows():
            kategori = (
                str(row["category"]).strip()
                if "category" in dataframe.columns and pd.notna(row["category"])
                else ""
            )
            pola = (
                str(row["patterns"]).strip()
                if "patterns" in dataframe.columns and pd.notna(row["patterns"])
                else ""
            )
            jawaban = (
                str(row["response"]).strip()
                if "response" in dataframe.columns and pd.notna(row["response"])
                else ""
            )
            referensi = (
                str(row["reference"]).strip()
                if "reference" in dataframe.columns and pd.notna(row["reference"])
                else ""
            )

            if not jawaban:
                continue

            bagian_teks = []
            if kategori:
                bagian_teks.append(f"Kategori: {kategori}")
            if pola:
                bagian_teks.append(f"Pertanyaan umum: {pola}")
            bagian_teks.append(f"Jawaban: {jawaban}")

            teks_index.append(" | ".join(bagian_teks))
            metadata.append(
                {
                    "id": (
                        str(row["id"])
                        if "id" in dataframe.columns and pd.notna(row["id"])
                        else str(idx + 1)
                    ),
                    "category": kategori,
                    "response": jawaban,
                    "reference": referensi,
                }
            )

        vektor = self.embedder.encode(teks_index, convert_to_tensor=True)
        return {"teks_index": teks_index, "metadata": metadata, "vektor": vektor}

    # ------------------------------------------------------------------
    # Helper RAG & Query Rewrite
    # ------------------------------------------------------------------
    def _cari_vektor(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        q_vec = self.embedder.encode(query, convert_to_tensor=True)
        hasil = util.semantic_search(q_vec, self.vector_db["vektor"], top_k=top_k)[0]
        dokumen: list[dict[str, Any]] = []
        for h in hasil:
            meta = self.vector_db["metadata"][h["corpus_id"]]
            dokumen.append(
                {
                    "skor": round(float(h["score"]), 3),
                    "category": meta["category"],
                    "response": meta["response"],
                    "reference": meta["reference"],
                }
            )
        return dokumen

    def _rewrite_query(self, query: str) -> str:
        prompt_rewrite = (
            "Ubah pertanyaan berikut menjadi kalimat pencarian singkat dan jelas "
            "dalam Bahasa Indonesia untuk database aplikasi belajar Iqro Qalamku "
            "(fitur aplikasi, akun, privasi, Room, kuis, dan cara mengajarkan huruf hijaiyah).\n"
            "Keluarkan HANYA kalimat hasil perbaikan, tanpa tanda kutip dan tanpa penjelasan.\n\n"
            f"Pertanyaan: {query}\n"
            "Pencarian yang lebih jelas:"
        )
        try:
            res = self.client.models.generate_content(
                model=self.model_gemini,
                contents=prompt_rewrite,
                config=types.GenerateContentConfig(temperature=0),
            )
            hasil = (res.text or query).strip()
            return hasil if hasil else query
        except Exception:
            return query

    def _eksekusi_cari_jawaban(self, pertanyaan: str) -> dict[str, Any]:
        dok_awal = self._cari_vektor(pertanyaan, top_k=TOP_K)
        skor_awal = dok_awal[0]["skor"] if dok_awal else 0.0

        di_rewrite = False
        query_akhir = pertanyaan
        dok_terbaik = dok_awal

        # Self-check: jika skor tertinggi di bawah threshold, rewrite 1x lalu cari ulang
        if skor_awal < THRESHOLD_RELEVAN:
            query_baru = self._rewrite_query(pertanyaan)
            if query_baru.lower() != pertanyaan.lower():
                dok_baru = self._cari_vektor(query_baru, top_k=TOP_K)
                skor_baru = dok_baru[0]["skor"] if dok_baru else 0.0
                if skor_baru > skor_awal:
                    dok_terbaik = dok_baru
                    query_akhir = query_baru
                    di_rewrite = True

        skor_tertinggi = dok_terbaik[0]["skor"] if dok_terbaik else 0.0
        return {
            "relevan": skor_tertinggi >= THRESHOLD_RELEVAN,
            "skor_tertinggi": skor_tertinggi,
            "query_dipakai": query_akhir,
            "di_rewrite": di_rewrite,
            "sumber": dok_terbaik,
        }

    def _eksekusi_cek_progres(self, email_terverifikasi: str) -> dict[str, Any]:
        akun = DATA_ORANG_TUA.get(email_terverifikasi)
        if not akun:
            return {"ditemukan": False, "pesan": "Data progres anak tidak ditemukan."}

        anak = akun["anak"]
        persen = round((anak["halaman"] / anak["total_halaman"]) * 100)
        return {
            "ditemukan": True,
            "nama_anak": anak["nama"],
            "iqro": anak["iqro"],
            "halaman": anak["halaman"],
            "total_halaman": anak["total_halaman"],
            "persen": persen,
            "huruf_sering_salah": anak["huruf_sering_salah"],
            "ringkasan": anak["ringkasan"],
        }

    # ------------------------------------------------------------------
    # System Instruction (Guardrail, Huruf Hijaiyah, & Persona Orang Tua)
    # ------------------------------------------------------------------
    def _bangun_system_instruction(self, sesi: SesiChatbot) -> str:
        aturan_umum = (
            "Kamu adalah 'Teman Qalamku', asisten web ramah dan sopan untuk membantu "
            "orang tua tentang aplikasi belajar Iqro & huruf hijaiyah Qalamku.\n"
            "- Gunakan Bahasa Indonesia yang ringkas (usahakan 2–4 kalimat), hangat, dan mudah dipahami.\n"
            "- Setiap kali menyebut atau membandingkan huruf hijaiyah (seperti ba, ta, tsa, jim, ha, kha, dll.), "
            "WAJIB sertakan karakter huruf hijaiyah aslinya langsung, contoh: **Ba (ب)**, **Ta (ت)**, **Tsa (ث)** "
            "(boleh sertakan harakat bila membantu, seperti بَ dan تَ).\n"
            "- Gunakan **tebal** secukupnya saja. Jangan gunakan bintang tunggal (*) untuk memiringkan kata "
            "dan jangan menumpuk tanda bintang.\n"
            "- Topik dibatasi pada aplikasi Qalamku, pembelajaran Iqro, dan huruf hijaiyah. "
            "Jika pengguna bertanya di luar topik tersebut, tolak dengan sopan dan arahkan "
            "kembali ke topik Iqro dan Qalamku.\n"
            "- Asisten bersifat read-only: tidak pernah mengubah atau menghapus data akun/progres.\n"
            "- Jangan mengarang fitur atau data progres anak yang tidak berasal dari hasil alat (tool).\n"
        )

        if not sesi.is_logged_in:
            return (
                aturan_umum
                + "\nSTATUS PENGGUNA: Pengunjung (BELUM LOGIN).\n"
                "- Untuk pertanyaan seputar aplikasi, fitur (seperti Room), privasi, atau cara belajar, "
                "panggil tool `cari_jawaban`.\n"
                "- Jika pengguna menanyakan progres belajar anaknya (misal: 'anak saya sudah sampai mana', "
                "'huruf apa yang sering salah'), panggil tool `minta_login` dan arahkan dengan singkat "
                "untuk menekan tombol 'Masuk sebagai orang tua' di bawah ini.\n"
                "- Untuk sapaan atau ucapan terima kasih, balas ramah tanpa memanggil tool."
            )

        return (
            aturan_umum
            + f"\nSTATUS PENGGUNA: Orang tua SUDAH LOGIN sebagai {sesi.nama_orang_tua}.\n"
            "- Jika pengguna menanyakan progres anak, panggil tool `cek_progres`.\n"
            "- Jika pengguna meminta saran cara mengajarkan atau membedakan huruf yang sering salah "
            "milik anaknya (misal: 'anak saya sering salah huruf ba, apa yang bisa saya lakukan?'), "
            "panggil `cek_progres` DAN `cari_jawaban`, lalu gabungkan kedua hasilnya menjadi satu saran "
            "praktis yang menyebut nama anak dan halaman Iqro-nya.\n"
            "- Untuk pertanyaan info aplikasi/fitur umum, cukup panggil `cari_jawaban`.\n"
            "- Jika hasil `cari_jawaban` kurang lengkap untuk tips dasar membedakan titik huruf hijaiyah "
            "(misalnya **Ba (ب)** satu titik di bawah, **Ta (ت)** dua titik di atas), boleh lengkapi dengan "
            "pengetahuan dasar Iqro yang pasti benar dan tetap ramah orang tua."
        )

    # ------------------------------------------------------------------
    # Eksekusi Agent Loop (mengembalikan dict/JSON siap pakai di frontend)
    # ------------------------------------------------------------------
    def chat(self, pesan_user: str, sesi: SesiChatbot) -> dict[str, Any]:
        # Deklarasi schema tool (eksekusi sebenarnya tetap dikendalikan oleh dispatcher)
        def cari_jawaban(pertanyaan: str) -> dict[str, Any]:
            """Mencari informasi resmi aplikasi Qalamku, fitur (Room/kuis/privasi/akun),
            dan cara mengajarkan huruf hijaiyah atau Iqro dari dataset RAG."""
            return {}

        def minta_login(alasan: str) -> dict[str, Any]:
            """Dipanggil HANYA saat pengunjung belum login menanyakan progres belajar anak,
            riwayat kuis, atau huruf yang sering salah milik anaknya sendiri."""
            return {}

        def cek_progres() -> dict[str, Any]:
            """Mengecek progres belajar Iqro anak milik orang tua yang sedang login (read-only):
            jilid Iqro, halaman saat ini, dan huruf hijaiyah yang masih sering salah di kuis."""
            return {}

        system_instruction = self._bangun_system_instruction(sesi)
        daftar_tools = (
            [cek_progres, cari_jawaban]
            if sesi.is_logged_in
            else [cari_jawaban, minta_login]
        )
        mode = "agent_parent" if sesi.is_logged_in else "rag_guest"

        agen_bekerja: list[str] = []
        show_login = False
        kartu_progres: dict[str, Any] | None = None
        tombol_aksi: list[str] = []

        riwayat_kerja = list(sesi.riwayat) + [
            types.Content(role="user", parts=[types.Part.from_text(text=pesan_user)])
        ]
        jawaban_akhir = "Maaf, saya belum bisa memproses pertanyaan tersebut. Silakan coba lagi."

        for _ in range(MAX_ITERASI):
            response = self.client.models.generate_content(
                model=self.model_gemini,
                contents=riwayat_kerja,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    tools=daftar_tools,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )

            if not response.function_calls:
                jawaban_akhir = (response.text or jawaban_akhir).strip()
                break

            riwayat_kerja.append(response.candidates[0].content)
            function_response_parts: list[types.Part] = []

            for fc in response.function_calls:
                nama_tool = fc.name
                args = dict(fc.args) if fc.args else {}

                if nama_tool == "cek_progres" and sesi.is_logged_in and sesi.email:
                    hasil_tool = self._eksekusi_cek_progres(sesi.email)
                    if hasil_tool.get("ditemukan"):
                        agen_bekerja.append(f"Mengecek progres {hasil_tool['nama_anak']}")
                        kartu_progres = {
                            "nama_anak": hasil_tool["nama_anak"],
                            "iqro": hasil_tool["iqro"],
                            "halaman": hasil_tool["halaman"],
                            "total_halaman": hasil_tool["total_halaman"],
                            "persen": hasil_tool["persen"],
                        }
                        huruf = hasil_tool.get("huruf_sering_salah", [])
                        if huruf:
                            btn_huruf = f"Lihat huruf {' dan '.join(huruf)}"
                            if btn_huruf not in tombol_aksi:
                                tombol_aksi.append(btn_huruf)
                        btn_hal = f"Lihat Iqro hal. {hasil_tool['halaman']}"
                        if btn_hal not in tombol_aksi:
                            tombol_aksi.append(btn_hal)
                    else:
                        agen_bekerja.append("Mengecek progres anak (data tidak ditemukan)")

                elif nama_tool == "cari_jawaban":
                    q = str(args.get("pertanyaan", pesan_user))
                    hasil_tool = self._eksekusi_cari_jawaban(q)
                    agen_bekerja.append(f"Mencari jawaban: {q}")
                    if hasil_tool.get("di_rewrite"):
                        agen_bekerja.append(
                            f"Memperbaiki kata kunci pencarian menjadi: {hasil_tool['query_dipakai']}"
                        )

                elif nama_tool == "minta_login" and not sesi.is_logged_in:
                    hasil_tool = {
                        "perlu_login": True,
                        "alasan": str(args.get("alasan", "Melihat progres anak")),
                        "tombol": "Masuk sebagai orang tua",
                    }
                    show_login = True
                    agen_bekerja.append("Meminta login sebagai orang tua")
                    if "Masuk sebagai orang tua" not in tombol_aksi:
                        tombol_aksi.append("Masuk sebagai orang tua")

                else:
                    hasil_tool = {
                        "error": f"Tool '{nama_tool}' tidak tersedia pada mode ini."
                    }

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=nama_tool,
                        response=hasil_tool,
                    )
                )

            riwayat_kerja.append(
                types.Content(role="user", parts=function_response_parts)
            )

        # Simpan memori percakapan bersih (maks. 6 pasang pesan terakhir)
        sesi.riwayat.extend(
            [
                types.Content(role="user", parts=[types.Part.from_text(text=pesan_user)]),
                types.Content(role="model", parts=[types.Part.from_text(text=jawaban_akhir)]),
            ]
        )
        sesi.riwayat = sesi.riwayat[-12:]

        return {
            "mode": mode,
            "agen_bekerja": agen_bekerja,
            "jawaban": jawaban_akhir,
            "show_login": show_login,
            "kartu_progres": kartu_progres,
            "tombol_aksi": tombol_aksi,
        }


# ==============================================================================
# 4. DEMO PENGUJIAN 4 LAYAR MOCKUP + GUARDRAIL
# ==============================================================================
def tampilkan_hasil(judul: str, pesan: str, hasil: dict[str, Any]) -> None:
    print("=" * 70)
    print(f"[SKENARIO] {judul}")
    print(f"User  : {pesan}")
    print(f"Mode  : {hasil['mode']}")
    if hasil["agen_bekerja"]:
        print("Agen bekerja:")
        for langkah in hasil["agen_bekerja"]:
            print(f"  - [v] {langkah}")
    print(f"Bot   : {hasil['jawaban']}")
    if hasil["kartu_progres"]:
        kp = hasil["kartu_progres"]
        print(
            f"Kartu : Iqro {kp['iqro']}, halaman {kp['halaman']}/{kp['total_halaman']} "
            f"({kp['persen']}%)"
        )
    if hasil["tombol_aksi"]:
        print(f"Tombol: {hasil['tombol_aksi']}")
    print("JSON  :", json.dumps(hasil, ensure_ascii=False))
    print()


def main() -> None:
    agent = TemanQalamkuAgent()
    sesi = SesiChatbot()

    # Layar 1a: Pengunjung tanya aplikasi (RAG)
    p1 = "Apa itu Room?"
    tampilkan_hasil("Layar 1a - Pengunjung (RAG)", p1, agent.chat(p1, sesi))

    # Layar 1b: Pengunjung tanya progres anak -> minta login
    p2 = "Anak saya sudah sampai mana?"
    tampilkan_hasil("Layar 1b - Pengunjung (Minta Login)", p2, agent.chat(p2, sesi))

    # Layar 2: Login orang tua di dalam panel chat
    print("=" * 70)
    print("[SKENARIO] Layar 2 - Login Orang Tua")
    print(sesi.login("ibu.aisyah@gmail.com", "123456"))
    print()

    # Layar 3: Setelah login -> 1 tool (cek_progres)
    p3 = "Anak saya sudah sampai mana?"
    tampilkan_hasil("Layar 3 - Orang Tua (1 Tool: cek_progres)", p3, agent.chat(p3, sesi))

    # Layar 4: Setelah login -> 2 tools (cek_progres + cari_jawaban)
    p4 = "Anak saya sering salah huruf ba, apa yang bisa saya lakukan?"
    tampilkan_hasil(
        "Layar 4 - Orang Tua (2 Tools: cek_progres + cari_jawaban)",
        p4,
        agent.chat(p4, sesi),
    )

    # Bonus Guardrail: di luar topik
    p5 = "Resep nasi goreng enak apa ya?"
    tampilkan_hasil("Bonus - Guardrail Di Luar Topik", p5, agent.chat(p5, sesi))


if __name__ == "__main__":
    main()