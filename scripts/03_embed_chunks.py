# -*- coding: utf-8 -*-
"""
Local embedding for chunk jsonl -> embeddings.npz + embedded index jsonl

Usage:
  python scripts/03_embed_chunks_local.py ^
    --jsonl ./out/chunks_v6.jsonl ^
    --out_dir ./out ^
    --model BAAI/bge-m3 ^
    --batch 32

Outputs:
  - out/embeddings_chunks_v6.npz    (ids + vectors)
  - out/chunks_v6.embedded.jsonl   (original chunk + embedding_id + embed_text_preview)
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

WS_RE = re.compile(r"\s+")

def norm_space(s: str) -> str:
    return WS_RE.sub(" ", (s or "")).strip()

def build_embed_text(chunk: dict) -> str:
    sp = norm_space(chunk.get("section_path", ""))
    t = chunk.get("type", "")
    text = chunk.get("text", "") or ""

    tag_map = {
        "narrative": "[NARRATIVE]",
        "table_row": "[TABLE_ROW]",
        "table": "[TABLE]",
        "image_ref": "[IMAGE_REF]",
    }
    tag = tag_map.get(t, "[CHUNK]")

    # 注意：不要把 table_html / 图片列表拼进 embedding 文本
    text_plain = text.strip()

    parts = []
    if sp:
        parts.append(sp)
    parts.append(tag)
    parts.append(text_plain)
    return "\n\n".join([p for p in parts if p])

def load_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"JSON parse error at line {i}: {e}")
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_chars", type=int, default=8000, help="truncate embed text to avoid extreme inputs")
    args = ap.parse_args()

    in_path = Path(args.jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_jsonl(in_path)

    # build embed texts
    ids = []
    embed_texts = []
    for c in chunks:
        cid = c.get("id")
        if not cid:
            raise ValueError("Found chunk without id")
        et = build_embed_text(c)
        et = et[: args.max_chars]
        ids.append(cid)
        embed_texts.append(et)

    # model
    model = SentenceTransformer(args.model)

    # encode
    vectors = model.encode(
        embed_texts,
        batch_size=args.batch,
        show_progress_bar=True,
        normalize_embeddings=True,  # 推荐：余弦相似度更稳
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    # save vectors
    base = in_path.stem
    vec_path = out_dir / f"embeddings_{base}.npz"
    np.savez_compressed(vec_path, ids=np.array(ids, dtype=object), vectors=vectors)

    # write embedded index jsonl (do NOT store vectors here)
    out_jsonl = out_dir / f"{base}.embedded.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for c, et in zip(chunks, embed_texts):
            c2 = dict(c)
            c2["embedding_id"] = c.get("id")
            c2["embed_text_preview"] = et[:200]
            f.write(json.dumps(c2, ensure_ascii=False) + "\n")

    print("=" * 80)
    print("EMBEDDING DONE")
    print(f"input_chunks: {len(chunks)}")
    print(f"vector_dim: {vectors.shape[1]}")
    print(f"vectors_saved: {vec_path}")
    print(f"index_saved: {out_jsonl}")
    print("=" * 80)

if __name__ == "__main__":
    main()
