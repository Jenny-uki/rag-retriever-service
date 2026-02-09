# -*- coding: utf-8 -*-
"""
FAISS Retriever API for Coze integration.

Run:
  uvicorn services.retriever_api:app --host 0.0.0.0 --port 8000

Test:
  curl -X POST "http://127.0.0.1:8000/retrieve" ^
    -H "Content-Type: application/json" ^
    -d "{\"query\":\"序厅弹幕屏是干什么的？\",\"topk\":8,\"threshold\":0.15,\"merge_by_section\":true}"

Config via env:
  RETR_INDEX=out/faiss_index.bin
  RETR_IDMAP=out/faiss_id_map.jsonl
  RETR_CHUNKS=out/chunks_v6.embedded.jsonl
  RETR_MODEL=BAAI/bge-m3
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from fastapi import FastAPI, Request  # ✅ CHANGED: add Request
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# Offline mode for transformers/hf hub
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

WS_RE = re.compile(r"\s+")

def norm_space(s: str) -> str:
    return WS_RE.sub(" ", (s or "")).strip()

def load_idmap(idmap_path: Path) -> Dict[int, str]:
    row_to_id = {}
    with idmap_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            row_to_id[int(obj["row"])] = obj["id"]
    return row_to_id

def load_chunks_map(chunks_path: Path) -> Dict[str, dict]:
    m = {}
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid = c.get("id")
            if cid:
                m[cid] = c
    return m

def get_images(chunk: dict) -> List[str]:
    md = chunk.get("metadata") or {}
    imgs = md.get("images") or []
    out, seen = [], set()
    for x in imgs:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out

def merge_by_section(hits: List[dict]) -> List[dict]:
    sec = {}
    for h in hits:
        c = h["chunk"]
        sp = c.get("section_path") or ""
        key = sp if sp else "(NO_SECTION)"
        if key not in sec:
            sec[key] = {
                "section_path": sp,
                "max_score": h["score"],
                "chunks": [],
                "images": [],
            }
        g = sec[key]
        g["max_score"] = max(g["max_score"], h["score"])
        g["chunks"].append(h)
        g["images"].extend(get_images(c))

    for g in sec.values():
        seen = set()
        imgs = []
        for x in g["images"]:
            if x in seen:
                continue
            seen.add(x)
            imgs.append(x)
        g["images"] = imgs

    groups = list(sec.values())
    groups.sort(key=lambda x: x["max_score"], reverse=True)
    return groups

def build_context_text(groups: List[dict], max_chars: int = 3000) -> str:
    parts = []
    used = 0
    for g in groups:
        sp = g["section_path"] or "(NO_SECTION)"
        header = f"## {sp}\n"
        if used + len(header) > max_chars:
            break
        parts.append(header)
        used += len(header)

        g_chunks = sorted(g["chunks"], key=lambda x: x["score"], reverse=True)[:2]
        for h in g_chunks:
            c = h["chunk"]
            t = norm_space((c.get("text") or "").strip())
            if not t:
                continue
            block = f"- ({c.get('type')}, id={c.get('id')}, score={h['score']:.3f}) {t}\n"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)

        parts.append("\n")
        used += 1
        if used >= max_chars:
            break

    return "".join(parts).strip()

# -------------------- API models --------------------

class RetrieveRequest(BaseModel):
    query: str = Field(..., description="User query")
    topk: int = Field(8, ge=1, le=50)
    threshold: float = Field(0.15, ge=-1.0, le=1.0)
    merge_by_section: bool = True
    max_context_chars: int = Field(3000, ge=200, le=20000)
    max_images: int = Field(6, ge=0, le=50)

class Citation(BaseModel):
    section_path: str
    chunk_id: str
    type: str
    score: float

class RetrieveResponse(BaseModel):
    query: str
    retrieval: Dict[str, Any]
    context_text: str
    citations: List[Citation]
    assets: Dict[str, Any]

# -------------------- App + global resources --------------------

app = FastAPI(title="FAISS Retriever API", version="1.0")

from fastapi.staticfiles import StaticFiles

IMAGES_DIR = r"C:/Users/hp/OneDrive - University of Aberdeen/实习/桌面机器人/rag_build/data_parsed/展厅详细介绍稿第一版/auto/images"
app.mount("/assets/images", StaticFiles(directory=IMAGES_DIR), name="images")

INDEX_PATH = Path(os.getenv("RETR_INDEX", "out/faiss_index.bin"))
IDMAP_PATH = Path(os.getenv("RETR_IDMAP", "out/faiss_id_map.jsonl"))
CHUNKS_PATH = Path(os.getenv("RETR_CHUNKS", "out/chunks_v6.embedded.jsonl"))

MODEL_NAME = os.getenv(
    "RETR_MODEL",
    r"C:\Users\hp\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181"
)

_index = None
_row_to_id = None
_chunks_map = None
_model = None

@app.on_event("startup")
def startup():
    global _index, _row_to_id, _chunks_map, _model

    if not INDEX_PATH.exists():
        raise RuntimeError(f"Missing index: {INDEX_PATH}")
    if not IDMAP_PATH.exists():
        raise RuntimeError(f"Missing idmap: {IDMAP_PATH}")
    if not CHUNKS_PATH.exists():
        raise RuntimeError(f"Missing chunks: {CHUNKS_PATH}")

    _index = faiss.read_index(str(INDEX_PATH))
    _row_to_id = load_idmap(IDMAP_PATH)
    _chunks_map = load_chunks_map(CHUNKS_PATH)
    _model = SentenceTransformer(MODEL_NAME)

@app.get("/health")
def health():
    return {
        "ok": True,
        "index": str(INDEX_PATH),
        "idmap": str(IDMAP_PATH),
        "chunks": str(CHUNKS_PATH),
        "model": MODEL_NAME,
        "chunks_count": len(_chunks_map) if _chunks_map else None,
    }

def _public_base_url(request: Request) -> str:
    """
    Build public base url from forwarded headers (Cloudflare/Reverse Proxy),
    fallback to request.base_url for local calls.
    """
    proto = request.headers.get("x-forwarded-proto")
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")

    # If forwarded headers exist, prefer them
    if proto and host:
        return f"{proto}://{host}".rstrip("/")

    # Fallback: FastAPI's base_url (works for local direct access)
    return str(request.base_url).rstrip("/")

@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest, request: Request):  # ✅ CHANGED: add request
    # Embed query
    q_vec = _model.encode([req.query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype=np.float32)

    # FAISS search
    scores, rows = _index.search(q_vec, req.topk)
    scores = scores[0].tolist()
    rows = rows[0].tolist()

    hits = []
    for sc, r in zip(scores, rows):
        if r < 0:
            continue
        sc = float(sc)
        if sc < req.threshold:
            continue
        cid = _row_to_id.get(int(r))
        if not cid:
            continue
        c = _chunks_map.get(cid)
        if not c:
            continue
        hits.append({"score": sc, "row": int(r), "id": cid, "chunk": c})

    if req.merge_by_section:
        groups = merge_by_section(hits)
    else:
        groups = [{
            "section_path": h["chunk"].get("section_path", ""),
            "max_score": h["score"],
            "chunks": [h],
            "images": get_images(h["chunk"]),
        } for h in hits]

    # assets: images (global de-dup)
    all_images = []
    for g in groups:
        all_images.extend(g["images"])
    seen = set()
    imgs2 = []
    for x in all_images:
        if x in seen:
            continue
        seen.add(x)
        imgs2.append(x)
    imgs2 = imgs2[: req.max_images]

    # ✅ CHANGED: convert filenames -> public URLs (no fixed domain)
    base = _public_base_url(request)
    img_urls = [f"{base}/assets/images/{name}" for name in imgs2]

    context_text = build_context_text(groups, max_chars=req.max_context_chars)

    citations = []
    for g in groups[:10]:
        if not g["chunks"]:
            continue
        top = sorted(g["chunks"], key=lambda x: x["score"], reverse=True)[0]
        c = top["chunk"]
        citations.append({
            "section_path": c.get("section_path", ""),
            "chunk_id": c.get("id", ""),
            "type": c.get("type", ""),
            "score": float(top["score"]),
        })

    return {
        "query": req.query,
        "retrieval": {
            "topk": req.topk,
            "threshold": req.threshold,
            "merge_by_section": req.merge_by_section,
            "hits": len(hits),
            "groups": len(groups),
        },
        "context_text": context_text,
        "citations": citations,
        "assets": {"images": img_urls},  # ✅ CHANGED
    }
