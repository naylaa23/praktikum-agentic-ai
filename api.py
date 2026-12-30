"""
FastAPI Backend untuk Chatbot Teman Qalamku (Agentic RAG)

Endpoints:
- GET  /health  -> cek status server, jumlah entri RAG, dan model Gemini
- POST /chat    -> kirim pesan (otomatis pilih mode rag_guest / agent_parent)
- POST /login   -> login orang tua di dalam panel chat
- POST /logout  -> keluar dan kembali ke mode pengunjung

Jalankan:
    uvicorn api:app --reload --port 8000
Uji coba interaktif (Swagger UI):
    http://127.0.0.1:8000/docs
"""

import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from qalamku_agentic_rag import SesiChatbot, TemanQalamkuAgent

# State global sederhana (saat produksi/multi-worker, ganti dengan Redis/database)
agent_instance: TemanQalamkuAgent | None = None
sessions: dict[str, SesiChatbot] = {}


def _ambil_atau_buat_sesi(session_id: str | None) -> tuple[str, SesiChatbot]:
    sid = (session_id or "").strip() or str(uuid.uuid4())
    if sid not in sessions:
        sessions[sid] = SesiChatbot()
    return sid, sessions[sid]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global agent_instance
    agent_instance = TemanQalamkuAgent()
    yield
    agent_instance = None
    sessions.clear()


app = FastAPI(
    title="Teman Qalamku Agentic RAG API",
    description="API dua mode (Pengunjung RAG & Orang Tua Agentic AI) untuk web Qalamku.",
    version="1.0.0",
    lifespan=lifespan,
)

# Atur origin frontend lewat .env (ALLOWED_ORIGINS), pisahkan dengan koma
origins_env = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,http://127.0.0.1:8000",
)
allowed_origins = [o.strip() for o in origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, examples=["Apa itu Room?"])
    session_id: str | None = Field(default=None, examples=["sesi-ibu-aisyah-1"])


class LoginRequest(BaseModel):
    email: str = Field(..., examples=["ibu.aisyah@gmail.com"])
    password: str = Field(..., examples=["123456"])
    session_id: str | None = Field(default=None, examples=["sesi-ibu-aisyah-1"])


class LogoutRequest(BaseModel):
    session_id: str = Field(..., examples=["sesi-ibu-aisyah-1"])


@app.get("/health")
def health_check() -> dict[str, Any]:
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent belum siap.")
    return {
        "status": "ok",
        "indexed_entries": len(agent_instance.vector_db["metadata"]),
        "model": agent_instance.model_gemini,
    }


@app.post("/chat")
def chat_endpoint(payload: ChatRequest) -> dict[str, Any]:
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent belum siap.")

    pesan = payload.message.strip()
    if not pesan:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    sid, sesi = _ambil_atau_buat_sesi(payload.session_id)
    hasil = agent_instance.chat(pesan, sesi)

    return {
        "session_id": sid,
        "is_logged_in": sesi.is_logged_in,
        "nama_orang_tua": sesi.nama_orang_tua,
        **hasil,
    }


@app.post("/login")
def login_endpoint(payload: LoginRequest) -> dict[str, Any]:
    sid, sesi = _ambil_atau_buat_sesi(payload.session_id)
    hasil = sesi.login(payload.email, payload.password)
    if not hasil["berhasil"]:
        raise HTTPException(status_code=401, detail=hasil["pesan"])

    return {
        "berhasil": True,
        "pesan": hasil["pesan"],
        "session_id": sid,
        "is_logged_in": sesi.is_logged_in,
        "nama_orang_tua": sesi.nama_orang_tua,
    }


@app.post("/logout")
def logout_endpoint(payload: LogoutRequest) -> dict[str, Any]:
    sid, sesi = _ambil_atau_buat_sesi(payload.session_id)
    hasil = sesi.logout()
    return {
        "berhasil": True,
        "pesan": hasil["pesan"],
        "session_id": sid,
        "is_logged_in": sesi.is_logged_in,
        "nama_orang_tua": sesi.nama_orang_tua,
    }