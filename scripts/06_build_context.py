# -*- coding: utf-8 -*-
"""
Build a context package from retrieval results:
query -> embed -> faiss -> fetch chunks -> build context JSON

Outputs a JSON that can be fed to LLM / agent.

Usage:
    python scripts/06_build_context.py ^
    --index ./out/faiss_index.bin ^
    --idmap ./out/faiss_id_map.jsonl ^
    --chunks ./out/chunks_v6.embedded.jsonl ^
    --model BAAI/bge-m3 ^
    --query "序厅弹幕屏是干什么的？" ^
    --topk 8 ^
    --threshold 0.15 ^
    --merge_by_section 1 ^
    --out ./out/context.json
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

WS_RE = re.compile(r"\s+")

def norm_space(s: str) -> str:
    return WS_RE.sub(" ", (s or "")).strip()

def load_idmap(idmap_path: Path):
    row_to_id = {}
    with idmap_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            row_to_id[int(obj["row"])] = obj["id"]
    return row_to_id

def load_chunks_map(chunks_path: Path):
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

def get_images(chunk: dict):
    md = chunk.get("metadata") or {}
    imgs = md.get("images") or []
    out, seen = [], set()
    for x in imgs:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out

def build_context_text(groups, max_chars=3000):
    """
    groups: list of {section_path, max_score, chunks:[...]}
    Build a readable context with section headers.
    """
    parts = []
    used = 0

    for g in groups:
        sp = g["section_path"] or "(NO_SECTION)"
        header = f"## {sp}\n"
        if used + len(header) > max_chars:
            break
        parts.append(header)
        used += len(header)

        # take top 2 chunks per section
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

def merge_by_section(hits):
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

    # de-dup images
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--idmap", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--query", required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--merge_by_section", type=int, default=1)
    ap.add_argument("--max_context_chars", type=int, default=3000)
    ap.add_argument("--max_images", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    index = faiss.read_index(str(Path(args.index)))
    row_to_id = load_idmap(Path(args.idmap))
    chunks_map = load_chunks_map(Path(args.chunks))

    model = SentenceTransformer(args.model)
    q_vec = model.encode([args.query], normalize_embeddings=True).astype(np.float32)

    scores, rows = index.search(q_vec, args.topk)
    scores = scores[0].tolist()
    rows = rows[0].tolist()

    hits = []
    for sc, r in zip(scores, rows):
        if r < 0:
            continue
        if float(sc) < args.threshold:
            continue
        cid = row_to_id.get(int(r))
        if not cid:
            continue
        c = chunks_map.get(cid)
        if not c:
            continue
        hits.append({"score": float(sc), "row": int(r), "id": cid, "chunk": c})

    if args.merge_by_section:
        groups = merge_by_section(hits)
    else:
        groups = [{
            "section_path": h["chunk"].get("section_path", ""),
            "max_score": h["score"],
            "chunks": [h],
            "images": get_images(h["chunk"]),
        } for h in hits]

    # build assets
    all_images = []
    for g in groups:
        all_images.extend(g["images"])
    # global de-dup + cap
    seen = set()
    imgs2 = []
    for x in all_images:
        if x in seen:
            continue
        seen.add(x)
        imgs2.append(x)
    imgs2 = imgs2[: args.max_images]

    context_text = build_context_text(groups, max_chars=args.max_context_chars)

    citations = []
    for g in groups[:10]:
        # cite top chunk per group
        top = sorted(g["chunks"], key=lambda x: x["score"], reverse=True)[0]
        c = top["chunk"]
        citations.append({
            "section_path": c.get("section_path", ""),
            "chunk_id": c.get("id"),
            "type": c.get("type"),
            "score": top["score"],
        })

    out_obj = {
        "query": args.query,
        "retrieval": {
            "topk": args.topk,
            "threshold": args.threshold,
            "merge_by_section": bool(args.merge_by_section),
            "hits": len(hits),
            "groups": len(groups),
        },
        "context_text": context_text,
        "citations": citations,
        "assets": {
            "images": imgs2
        }
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] context saved: {out_path}")

if __name__ == "__main__":
    main()
