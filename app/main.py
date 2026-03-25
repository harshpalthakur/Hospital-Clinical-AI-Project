"""
main.py - Hospital LLM Edge API
Run: uvicorn app.main:app --reload --port 8000
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.routers import chat, health, rag
from app.routers import auth as auth_router
from app.config import settings
from app.middleware.logging import RequestLoggingMiddleware, get_recent_logs
from app.db.database import init_db
from app.rag.store import rag_store

app = FastAPI(
    title=f"{settings.hospital_name} - Clinical AI Assistant",
    description="Private AI for hospitals. No cloud. No data leaks. DISHA compliant.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router, prefix="/api")
app.include_router(chat.router,        prefix="/api")
app.include_router(health.router,      prefix="/api")
app.include_router(rag.router,         prefix="/api")


@app.get("/api/logs", tags=["Dev"])
async def recent_logs(n: int = 50):
    return {"logs": get_recent_logs(n)}


FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.on_event("startup")
async def startup():
    # Initialise database and create default users
    init_db()
    # Reload persisted RAG chunks into memory
    rag_store.load_from_db()

    print(f"\n{'='*55}")
    print(f"  {settings.hospital_name} - Clinical AI")
    print(f"  Model  : {settings.model_name}")
    print(f"  Ollama : {settings.ollama_url}")
    print(f"  UI     : http://localhost:8000")
    print(f"  Docs   : http://localhost:8000/docs")
    print(f"  Default logins:")
    print(f"    admin   / admin123  (admin)")
    print(f"    doctor1 / doctor123 (doctor)")
    print(f"    nurse1  / nurse123  (nurse)")
    print(f"{'='*55}\n")