FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install \
    fastapi uvicorn[standard] httpx python-multipart \
    pydantic pydantic-settings python-dotenv requests \
    python-jose[cryptography] passlib[bcrypt] pypdf

FROM python:3.11-slim
LABEL description="Hospital Clinical AI â Local LLM Edge"
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/       ./app/
COPY frontend/  ./frontend/
COPY .env       ./.env
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
