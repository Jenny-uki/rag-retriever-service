# -*- coding: utf-8 -*-
"""
uery → embed
    → FAISS.search(topK)
    → 得到 (row_id, score)
    → id_map: row → chunk_id
    → chunks.jsonl: id → text / metadata
    → 打印出来
检索 + 人类可读调试输出

End-to-end retrieval:
query -> embed -> faiss search -> id_map -> chunks -> optional merge -> print.

Usage:
  python scripts/05_faiss_retrieve.py ^
    --index ./out/faiss_index.bin ^
    --idmap ./out/faiss_id_map.jsonl ^
    --chunks ./out/chunks_v6.embedded.jsonl ^
    --model BAAI/bge-m3 ^
    --query "序厅弹幕屏是干什么的？" ^
    --topk 8 ^
    --threshold 0.25 ^
    --merge_by_section 1

Notes:
- This expects your document vectors were normalized and indexed with IndexFlatIP (cosine via inner product).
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
    # row -> id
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
    # id -> chunk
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

def chunk_preview_text(c: dict, max_chars: int = 500) -> str:
    t = (c.get("text") or "").strip()
    t = norm_space(t)
    return t[:max_chars] + ("..." if len(t) > max_chars else "")

def chunk_images(c: dict):
    md = c.get("metadata") or {}
    imgs = md.get("images") or []
    # de-dup while keeping order
    seen = set()
    out = []
    for x in imgs:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out

def chunk_table_html(c: dict):
    if c.get("type") != "table":
        return None
    md = c.get("metadata") or {}
    html = md.get("table_html")
    return html

def merge_hits_by_section(hits):
    """
    hits: list of dict {score, id, chunk}
    merge to section groups, keep max score, concatenate narrative texts, collect images, keep tables as separate.
    """
    sec_groups = {}
    for h in hits:
        c = h["chunk"]
        sp = c.get("section_path") or ""
        key = sp if sp else "(NO_SECTION)"
        if key not in sec_groups:
            sec_groups[key] = {
                "section_path": sp,
                "max_score": h["score"],
                "chunks": [],
                "images": [],
                "tables": [],
                "table_rows": [],
            }
        g = sec_groups[key]
        g["max_score"] = max(g["max_score"], h["score"])
        g["chunks"].append(h)

        # collect attachments
        imgs = chunk_images(c)
        g["images"].extend(imgs)

        if c.get("type") == "table":
            html = chunk_table_html(c)
            if html:
                g["tables"].append({"id": c.get("id"), "table_block_id": (c.get("metadata") or {}).get("table_block_id"), "table_html": html})
        if c.get("type") == "table_row":
            g["table_rows"].append({"id": c.get("id"), "text": c.get("text", "")})

    # de-dup images per group
    for g in sec_groups.values():
        seen = set()
        imgs2 = []
        for x in g["images"]:
            if x in seen:
                continue
            seen.add(x)
            imgs2.append(x)
        g["images"] = imgs2

    merged = list(sec_groups.values())
    merged.sort(key=lambda x: x["max_score"], reverse=True)
    return merged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="faiss_index.bin")
    ap.add_argument("--idmap", required=True, help="faiss_id_map.jsonl")
    ap.add_argument("--chunks", required=True, help="chunks_v6.embedded.jsonl (or any chunk jsonl with id/text/metadata)")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--query", required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.0, help="cosine threshold (0~1), filter low scores")
    ap.add_argument("--merge_by_section", type=int, default=1, help="1 to merge by section_path, 0 to show raw hits")
    ap.add_argument("--max_print", type=int, default=5, help="max results to print")
    ap.add_argument("--max_chars", type=int, default=500, help="max chars per chunk preview")
    ap.add_argument("--max_images", type=int, default=6, help="max images to show per result")
    args = ap.parse_args()

    index = faiss.read_index(str(Path(args.index)))
    row_to_id = load_idmap(Path(args.idmap))
    chunks_map = load_chunks_map(Path(args.chunks))

    # Embed query
    model = SentenceTransformer(args.model)
    q_vec = model.encode([args.query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype=np.float32)

    # Search
    scores, rows = index.search(q_vec, args.topk)
    scores = scores[0].tolist()
    rows = rows[0].tolist()

    hits = []
    for sc, r in zip(scores, rows):
        if r < 0:
            continue
        if sc < args.threshold:
            continue
        cid = row_to_id.get(int(r))
        if not cid:
            continue
        c = chunks_map.get(cid)
        if not c:
            continue
        hits.append({"score": float(sc), "row": int(r), "id": cid, "chunk": c})

    print("=" * 80)
    print("RETRIEVAL RESULT")
    print(f"Query: {args.query}")
    print(f"topk={args.topk} threshold={args.threshold} merge_by_section={args.merge_by_section}")
    print(f"hits_after_filter: {len(hits)}")
    print("=" * 80)

    if not hits:
        print("No hits. Try: lower threshold (e.g., 0.1) or increase topk (e.g., 15).")
        return

    if args.merge_by_section:
        merged = merge_hits_by_section(hits)[: args.max_print]
        for i, g in enumerate(merged, 1):
            sp = g["section_path"] or "(NO_SECTION)"
            print(f"\n[{i}] section_score={g['max_score']:.4f}")
            print(f"Section: {sp}")

            # show representative chunks (top 2 within section)
            g_chunks_sorted = sorted(g["chunks"], key=lambda x: x["score"], reverse=True)
            for j, h in enumerate(g_chunks_sorted[:2], 1):
                c = h["chunk"]
                print(f"  - hit{j}: score={h['score']:.4f} type={c.get('type')} id={c.get('id')}")
                print(f"    {chunk_preview_text(c, max_chars=args.max_chars)}")

            # attachments
            if g["images"]:
                imgs = g["images"][: args.max_images]
                print(f"  Images({len(imgs)}/{len(g['images'])}): {imgs}")

            if g["tables"]:
                print(f"  Tables: {len(g['tables'])} (HTML stored in chunk metadata)")
                for tb in g["tables"][:2]:
                    print(f"    - table_id={tb['id']} table_block_id={tb['table_block_id']}")

            if g["table_rows"]:
                # show a few rows as preview
                print(f"  Table rows: {len(g['table_rows'])}")
                for tr in g["table_rows"][:3]:
                    t = norm_space(tr["text"])[:200]
                    print(f"    - {tr['id']}: {t}")

    else:
        # raw hits
        for i, h in enumerate(hits[: args.max_print], 1):
            c = h["chunk"]
            print(f"\n[{i}] score={h['score']:.4f} row={h['row']} type={c.get('type')} id={h['id']}")
            print(f"Section: {c.get('section_path','')}")
            print(chunk_preview_text(c, max_chars=args.max_chars))
            imgs = chunk_images(c)
            if imgs:
                print(f"Images({min(len(imgs), args.max_images)}/{len(imgs)}): {imgs[: args.max_images]}")
            if c.get("type") == "table":
                print("Table HTML exists (metadata.table_html).")

    print("\n" + "=" * 80)
    print("TIP: If you want more recall, try --topk 15 --threshold 0.1")
    print("TIP: If results are noisy, try --threshold 0.3 or --merge_by_section 1")
    print("=" * 80)


if __name__ == "__main__":
    main()
