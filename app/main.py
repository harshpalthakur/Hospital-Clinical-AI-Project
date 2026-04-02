"""
main.py - Hospital LLM Edge API
Run: uvicorn app.main:app --reload --port 8000
"""

import os
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.auth.security import require_role
from app.routers import chat, health, rag
from app.routers import auth as auth_router
from app.config import settings
from app.middleware.logging import RequestLoggingMiddleware, get_recent_logs
from app.db.database import init_db
from app.rag.store import rag_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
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
    if settings.bootstrap_admin_username:
        print(f"  Bootstrap admin: {settings.bootstrap_admin_username}")
    elif settings.seed_demo_users:
        print("  Demo users are enabled for first-run convenience.")
        print("  Disable SEED_DEMO_USERS and set bootstrap admin credentials before production.")
    print(f"{'='*55}\n")

    yield


app = FastAPI(
    title=f"{settings.hospital_name} - Clinical AI Assistant",
    description="Private AI for hospitals. No cloud. No data leaks. DISHA compliant.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(auth_router.router, prefix="/api")
app.include_router(chat.router,        prefix="/api")
app.include_router(health.router,      prefix="/api")
app.include_router(rag.router,         prefix="/api")


@app.get("/api/logs", tags=["Dev"])
async def recent_logs(
    n: int = 50,
    user: dict = Depends(require_role("admin")),
):
    return {"logs": get_recent_logs(n)}


FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
