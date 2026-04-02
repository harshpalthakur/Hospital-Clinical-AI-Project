"""
rag.py  ─  Upgraded RAG Router
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Upgrades over v1:
  ✅ Confidence scoring on every response
  ✅ Hallucination prevention — refuses to guess
     when no relevant document is found
  ✅ Semantic score + BM25 score exposed in API
  ✅ Re-rank score exposed in API
  ✅ Streaming RAG endpoint (/rag/stream)
  ✅ Evaluation endpoint  (/rag/evaluate)  — admin only
  ✅ Richer source citations with confidence labels
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import io
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

from app.rag.store import rag_store, CONFIDENCE_THRESHOLD
from app.llm_client import generate, generate_stream
from app.auth.security import get_current_user, require_role
from app.db.database import log_action, list_sources as db_list_sources

router = APIRouter(tags=["RAG — Document Q&A"])


# ── Request / Response models ──────────────────────────────────────

class IngestTextRequest(BaseModel):
    text:       str = Field(..., min_length=10)
    source:     str = "manual"
    department: str = "all"
    doc_type:   str = "general"


class IngestResponse(BaseModel):
    chunks_indexed:        int
    source:                str
    total_docs_in_store:   int
    pages:                 Optional[int] = None
    ocr_used:              bool          = False


class AskRequest(BaseModel):
    question:     str  = Field(..., min_length=3)
    top_k:        int  = Field(default=5, ge=1, le=10)
    show_sources: bool = True


class SourceRef(BaseModel):
    source:         str
    chunk_index:    int
    page_num:       Optional[int] = None
    score:          float          # hybrid score
    semantic_score: float
    bm25_score:     float
    rerank_score:   float
    confidence:     str            # "high" | "medium" | "low"
    snippet:        str


class AskResponse(BaseModel):
    answer:               str
    sources:              list[SourceRef]
    context_chunks_used:  int
    overall_confidence:   str   # "high" | "medium" | "low" | "none"
    hallucination_risk:   bool  # True if AI used general knowledge


class StoreStatus(BaseModel):
    total_chunks: int
    sources:      list[dict]


# ── Ingest text ────────────────────────────────────────────────────

@router.post("/rag/ingest", response_model=IngestResponse)
async def ingest_text(
    req:  IngestTextRequest,
    user: dict = Depends(get_current_user),
):
    doc_ids = rag_store.add_text(
        text=req.text, source=req.source,
        department=req.department, doc_type=req.doc_type,
        uploaded_by=user["username"],
    )
    log_action(user["username"], "INGEST_TEXT", f"source={req.source}")
    return IngestResponse(
        chunks_indexed=len(doc_ids),
        source=req.source,
        total_docs_in_store=rag_store.doc_count,
    )


# ── Ingest TXT file ────────────────────────────────────────────────

@router.post("/rag/ingest/file", response_model=IngestResponse)
async def ingest_txt(
    file:       UploadFile = File(...),
    department: str        = Query(default="all"),
    doc_type:   str        = Query(default="general"),
    user:       dict       = Depends(get_current_user),
):
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=422, detail="Use /ingest/pdf for PDF files.")
    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    doc_ids = rag_store.add_text(
        text=text, source=file.filename,
        department=department, doc_type=doc_type,
        uploaded_by=user["username"],
    )
    log_action(user["username"], "INGEST_TXT", file.filename)
    return IngestResponse(
        chunks_indexed=len(doc_ids),
        source=file.filename,
        total_docs_in_store=rag_store.doc_count,
    )


# ── Ingest PDF ─────────────────────────────────────────────────────

@router.post("/rag/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf(
    file:       UploadFile = File(...),
    department: str        = Query(default="all"),
    doc_type:   str        = Query(default="general"),
    user:       dict       = Depends(get_current_user),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only .pdf files supported.")

    content    = await file.read()
    ocr_used   = False
    page_texts = []
    num_pages  = 0

    try:
        from pypdf import PdfReader
        reader    = PdfReader(io.BytesIO(content))
        num_pages = len(reader.pages)
        for i, page in enumerate(reader.pages):
            pt = page.extract_text()
            if pt and pt.strip():
                page_texts.append((i + 1, pt.strip()))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not open PDF: {e}")

    # OCR fallback for scanned PDFs
    if not page_texts:
        try:
            import pytesseract
            from pdf2image import convert_from_bytes
            images = convert_from_bytes(content, dpi=200)
            for i, img in enumerate(images):
                pt = pytesseract.image_to_string(img, lang="eng")
                if pt and pt.strip():
                    page_texts.append((i + 1, pt.strip()))
            ocr_used = True
        except ImportError:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Scanned PDF — no text layer found. "
                    "Install Tesseract + Poppler then: pip install pytesseract pdf2image Pillow"
                ),
            )
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"OCR failed: {e}")

    if not page_texts:
        raise HTTPException(status_code=422, detail="No readable text found in this PDF.")

    total_chunks = 0
    for page_num, page_text in page_texts:
        ids = rag_store.add_text(
            text=page_text,
            source=file.filename,
            department=department,
            doc_type=doc_type,
            uploaded_by=user["username"],
            metadata={"page_num": page_num},
        )
        total_chunks += len(ids)

    log_action(
        user["username"], "INGEST_PDF",
        f"file={file.filename} pages={num_pages} chunks={total_chunks} ocr={ocr_used}",
    )
    return IngestResponse(
        chunks_indexed=total_chunks,
        source=file.filename,
        total_docs_in_store=rag_store.doc_count,
        pages=num_pages,
        ocr_used=ocr_used,
    )


# ── Ask (Q&A with hallucination prevention) ────────────────────────

@router.post("/rag/ask", response_model=AskResponse)
async def ask(
    req:  AskRequest,
    user: dict = Depends(get_current_user),
):
    dept_filter = None if user["role"] == "admin" else user["department"]
    results     = rag_store.search(req.question, top_k=req.top_k, department=dept_filter)

    log_action(user["username"], "ASK", req.question[:120])

    # ── Hallucination prevention ────────────────────────────────────
    high_quality = [r for r in results if r.score >= CONFIDENCE_THRESHOLD]
    hallucination_risk = False

    if high_quality:
        overall_confidence = high_quality[0].confidence
        context_parts      = []
        for i, r in enumerate(high_quality, 1):
            page_info = f", Page {r.document.page_num}" if r.document.page_num else ""
            context_parts.append(
                f"[Source {i}: {r.document.source}{page_info}]\n{r.document.text}"
            )
        context_block = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are a precise medical document assistant for a hospital. "
            "Answer ONLY using the provided document text. "
            "Always cite which source and page you are referencing. "
            "If the answer is not clearly stated in the documents, say exactly: "
            "'This information was not found in the uploaded documents.' "
            "Be concise, accurate, and never add information not present in the documents."
        )
        prompt = (
            f"Hospital documents:\n\n{context_block}\n\n---\n\n"
            f"Question from {user['role']} ({user['department']} dept): "
            f"{req.question}\n\nAnswer:"
        )
    else:
        # No relevant documents found — refuse to hallucinate
        hallucination_risk = True
        overall_confidence = "none"
        system_prompt      = (
            "You are a hospital assistant. "
            "No relevant documents were found for this question. "
            "State clearly that no relevant documents were found and advise the user "
            "to upload the relevant clinical document first. "
            "Do NOT provide clinical information from general knowledge."
        )
        prompt = (
            f"No relevant documents found for: {req.question}\n\n"
            "Tell the user no relevant documents were found and what to do."
        )

    try:
        result = await generate(prompt=prompt, system=system_prompt)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}")

    sources = []
    if req.show_sources:
        sources = [
            SourceRef(
                source=r.document.source,
                chunk_index=r.document.chunk_index,
                page_num=r.document.page_num,
                score=r.score,
                semantic_score=r.semantic_score,
                bm25_score=r.bm25_score,
                rerank_score=r.rerank_score,
                confidence=r.confidence,
                snippet=r.document.text[:200] + ("…" if len(r.document.text) > 200 else ""),
            )
            for r in results
        ]

    return AskResponse(
        answer=result.get("response", ""),
        sources=sources,
        context_chunks_used=len(high_quality),
        overall_confidence=overall_confidence,
        hallucination_risk=hallucination_risk,
    )


# ── Streaming RAG ─────────────────────────────────────────────────

@router.post("/rag/stream")
async def ask_stream(
    req:  AskRequest,
    user: dict = Depends(get_current_user),
):
    """Stream RAG answer tokens via Server-Sent Events."""
    dept_filter  = None if user["role"] == "admin" else user["department"]
    results      = rag_store.search(req.question, top_k=req.top_k, department=dept_filter)
    high_quality = [r for r in results if r.score >= CONFIDENCE_THRESHOLD]

    log_action(user["username"], "ASK_STREAM", req.question[:120])

    if high_quality:
        context_parts = [
            f"[Source {i+1}: {r.document.source}"
            + (f", Page {r.document.page_num}" if r.document.page_num else "")
            + f"]\n{r.document.text}"
            for i, r in enumerate(high_quality)
        ]
        context_block = "\n\n---\n\n".join(context_parts)
        system_prompt = (
            "You are a precise medical document assistant. "
            "Answer only from the provided documents. Cite sources."
        )
        prompt = (
            f"Hospital documents:\n\n{context_block}\n\n---\n\n"
            f"Question: {req.question}\n\nAnswer:"
        )
    else:
        system_prompt = "You are a hospital assistant."
        prompt        = (
            f"No relevant documents found for: {req.question}. "
            "Tell the user no documents were found and they should upload relevant clinical documents."
        )

    async def token_generator():
        # Send metadata first
        import json
        meta = {
            "type":        "meta",
            "confidence":  high_quality[0].confidence if high_quality else "none",
            "chunks_used": len(high_quality),
            "sources": [
                {"source": r.document.source, "page": r.document.page_num, "score": r.score}
                for r in results[:3]
            ],
        }
        yield f"data: {json.dumps(meta)}\n\n"

        try:
            async for token in generate_stream(prompt=prompt, system=system_prompt):
                yield f"data: {token}\n\n"
        except Exception as exc:
            yield f"data: [ERROR] {exc}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Evaluation endpoint (admin only) ──────────────────────────────

@router.post("/rag/evaluate")
async def evaluate(
    top_k: int  = Query(default=5, ge=1, le=10),
    user:  dict = Depends(require_role("admin")),
):
    """
    Run the built-in RAG evaluation benchmark.
    Returns retrieval accuracy, MRR, keyword accuracy, latency.
    Admin only.
    """
    from app.rag.evaluation import RAGEvaluator
    from app.llm_client    import generate as llm_gen

    evaluator = RAGEvaluator(rag_store=rag_store, llm_generate_fn=llm_gen)
    report    = await evaluator.run(top_k=top_k)
    log_action(user["username"], "RAG_EVALUATE",
               f"acc={report.retrieval_accuracy}% mrr={report.mean_mrr:.3f}")
    return report


# ── Status & management ───────────────────────────────────────────

@router.get("/rag/status", response_model=StoreStatus)
async def status(user: dict = Depends(get_current_user)):
    sources = db_list_sources()
    if user["role"] != "admin":
        sources = [
            source for source in sources
            if source.get("department") in ("all", user["department"])
        ]
    return StoreStatus(
        total_chunks=sum(source.get("chunks", 0) for source in sources),
        sources=sources,
    )


@router.delete("/rag/source/{source_name}")
async def delete_source(
    source_name: str,
    user:        dict = Depends(get_current_user),
):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    rag_store.delete_source(source_name)
    log_action(user["username"], "DELETE_SOURCE", source_name)
    return {"message": f"Deleted: {source_name}"}


@router.delete("/rag/clear")
async def clear_store(user: dict = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    rag_store.clear()
    log_action(user["username"], "CLEAR_STORE")
    return {"message": "Store cleared.", "total_chunks": 0}
