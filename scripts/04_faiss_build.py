# -*- coding: utf-8 -*-
"""
Build FAISS index from embeddings npz, and run search queries.

Input:
  - embeddings_*.npz  (ids + vectors)
  - chunks jsonl      (must contain id, text, section_path, type, metadata)

Output:
  - faiss_index.bin
  - id_map.jsonl (id -> row index mapping)
  - quick_search demo

Usage:
  python scripts/04_faiss_build_and_search.py ^
    --npz ./out/embeddings_chunks_v6.npz ^
    --chunks ./out/chunks_v6.embedded.jsonl ^
    --out_dir ./out ^
    --topk 8 ^
    --query "序厅弹幕屏介绍"
"""

import argparse
import json
from pathlib import Path

import numpy as np

def load_npz(npz_path: Path):
    data = np.load(npz_path, allow_pickle=True)
    ids = data["ids"].tolist()
    vecs = data["vectors"].astype(np.float32)
    return ids, vecs

def load_chunks_jsonl(path: Path):
    m = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid = c.get("id")
            if cid:
                m[cid] = c
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--query", default=None, help="optional query for demo search")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids, vecs = load_npz(Path(args.npz))
    chunks_map = load_chunks_jsonl(Path(args.chunks))

    # sanity: ensure we have all metadata
    missing = [cid for cid in ids if cid not in chunks_map]
    if missing:
        print(f"[WARN] {len(missing)} ids not found in chunks jsonl. Example: {missing[:5]}")
        print("Make sure --chunks is the jsonl that contains the same ids as npz.")
        # still proceed, but search results for missing ids cannot be rendered

    # Build FAISS index (cosine similarity via inner product; vectors already normalized)
    import faiss
    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)

    index_path = out_dir / "faiss_index.bin"
    faiss.write_index(index, str(index_path))

    # persist id map in row order
    idmap_path = out_dir / "faiss_id_map.jsonl"
    with idmap_path.open("w", encoding="utf-8") as f:
        for i, cid in enumerate(ids):
            f.write(json.dumps({"row": i, "id": cid}, ensure_ascii=False) + "\n")

    print("=" * 80)
    print("FAISS BUILD DONE")
    print(f"vectors: {len(ids)} | dim: {dim}")
    print(f"index_saved: {index_path}")
    print(f"idmap_saved: {idmap_path}")
    print("=" * 80)

    if not args.query:
        return

    # Quick demo search: embed query using same model? (we do a minimal approach)
    # For a real pipeline, you will reuse your embedding model encode(query).
    print("\n[NOTE] For demo search, please use the same embedding model to encode the query.")
    print("This script expects you to provide a query vector in future; below is guidance.\n")
    print("Next step: I will give you scripts/04_faiss_search.py that loads the embedding model and searches end-to-end.")

if __name__ == "__main__":
    main()
