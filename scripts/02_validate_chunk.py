# -*- coding: utf-8 -*-
"""
Chunking validation script for RAG.

Checks:
- empty / placeholder chunks
- type distribution
- narrative length distribution (after removing [IMAGE:...])
- per-section fragmentation
- image_ref aggregation sanity
- table/table_row coverage per table_block_id
- optional ID stability comparison between two jsonl outputs

Usage:
  python scripts/02_validate_chunk.py --jsonl out/chunks_v6.jsonl
  python scripts/02_validate_chunk.py --jsonl out/chunks_v6.jsonl --report out/chunks_v6.validation.txt
  python scripts/02_validate_chunk.py --jsonl out/chunks_v6.jsonl --compare out/chunks_v6_rerun.jsonl --report out/compare.txt
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from statistics import median

IMAGE_MARK_RE = re.compile(r"\[IMAGE:[^\]]+\]")
PLACEHOLDER_RE = re.compile(r"^\s*[-—\s]*未收集到相关信息[-—\s]*\s*$")

def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"JSON parse error at line {i}: {e}")
    return items

def strip_images(text: str) -> str:
    return IMAGE_MARK_RE.sub("", text or "")

def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()

def pct(a: int, b: int) -> float:
    return 0.0 if b == 0 else (a / b * 100.0)

def quantiles(lengths):
    if not lengths:
        return {}
    ls = sorted(lengths)

    def q(p):
        idx = int(round((len(ls) - 1) * p))
        return ls[idx]

    return {
        "p10": q(0.10),
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "p90": q(0.90),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="chunk jsonl file")
    ap.add_argument("--compare", default=None, help="optional second jsonl to compare id stability")
    ap.add_argument("--short", type=int, default=80, help="narrative short threshold (chars)")
    ap.add_argument("--long", type=int, default=1000, help="narrative long threshold (chars)")
    ap.add_argument("--frag", type=int, default=6, help="section fragmentation warn threshold (narrative chunks per section)")
    ap.add_argument("--report", default=None, help="optional path to save validation report (txt)")
    args = ap.parse_args()

    # ---------- logging (terminal + optional file) ----------
    lines = []

    def log(s=""):
        # Keep it robust: always store string
        s = "" if s is None else str(s)
        print(s)
        lines.append(s)

    chunks = load_jsonl(args.jsonl)

    # ---------- Basic sanity ----------
    types = Counter()
    empty_text = []
    placeholder = []
    missing_id = []
    missing_type = []
    missing_text = []
    missing_section = []

    for idx, c in enumerate(chunks):
        cid = c.get("id")
        ctype = c.get("type")
        text = c.get("text")
        sp = c.get("section_path")

        if not cid:
            missing_id.append(idx)
        if not ctype:
            missing_type.append(cid or f"row#{idx}")
        if text is None:
            missing_text.append(cid or f"row#{idx}")
        if sp is None:
            missing_section.append(cid or f"row#{idx}")

        types[ctype] += 1

        if not (text or "").strip():
            empty_text.append(cid or f"row#{idx}")
        else:
            plain = norm_space(strip_images(text))
            if PLACEHOLDER_RE.match(plain):
                placeholder.append(cid or f"row#{idx}")

    # ---------- Narrative length stats ----------
    nar_lengths = []
    nar_short_ids = []
    nar_long_ids = []

    for c in chunks:
        if c.get("type") != "narrative":
            continue
        text = c.get("text", "")
        plain = norm_space(strip_images(text))
        L = len(plain)
        nar_lengths.append(L)
        if L < args.short:
            nar_short_ids.append((c.get("id"), L, c.get("section_path", "")))
        if L > args.long:
            nar_long_ids.append((c.get("id"), L, c.get("section_path", "")))

    q = quantiles(nar_lengths)

    # ---------- Per-section fragmentation ----------
    sec_to_nar = defaultdict(list)
    for c in chunks:
        if c.get("type") == "narrative":
            sec_to_nar[c.get("section_path", "")].append(c)

    fragmented = []
    for sp, lst in sec_to_nar.items():
        if len(lst) >= args.frag:
            fragmented.append((sp, len(lst)))
    fragmented.sort(key=lambda x: x[1], reverse=True)

    # ---------- Image checks ----------
    img_marker_in_text = []
    for c in chunks:
        if c.get("type") == "narrative":
            if IMAGE_MARK_RE.search(c.get("text", "")):
                img_marker_in_text.append(c.get("id"))

    imgref_no_images = []
    imgref_by_section = defaultdict(int)
    for c in chunks:
        if c.get("type") == "image_ref":
            imgs = (c.get("metadata") or {}).get("images") or []
            if not imgs:
                imgref_no_images.append(c.get("id"))
            imgref_by_section[c.get("section_path", "")] += 1

    imgref_dense = sorted(
        [(sp, n) for sp, n in imgref_by_section.items() if n >= 5],
        key=lambda x: x[1],
        reverse=True,
    )

    # ---------- Table coverage ----------
    table_blocks_table = defaultdict(int)
    table_blocks_row = defaultdict(int)

    for c in chunks:
        t = c.get("type")
        md = c.get("metadata") or {}
        if t == "table":
            bid = md.get("table_block_id")
            if isinstance(bid, int):
                table_blocks_table[bid] += 1
        if t == "table_row":
            bid = md.get("table_block_id")
            if isinstance(bid, int):
                table_blocks_row[bid] += 1

    all_bids = sorted(set(table_blocks_table.keys()) | set(table_blocks_row.keys()))
    table_issues = []
    for bid in all_bids:
        if table_blocks_table.get(bid, 0) == 0:
            table_issues.append(f"TABLE_BLOCK_{bid}: missing type=table")
        if table_blocks_row.get(bid, 0) == 0:
            table_issues.append(f"TABLE_BLOCK_{bid}: missing type=table_row")

    # ---------- Optional ID stability ----------
    stability = None
    if args.compare:
        chunks2 = load_jsonl(args.compare)
        ids1 = {c.get("id") for c in chunks if c.get("id")}
        ids2 = {c.get("id") for c in chunks2 if c.get("id")}
        inter = len(ids1 & ids2)
        stability = {
            "file1_count": len(ids1),
            "file2_count": len(ids2),
            "intersection": inter,
            "keep_rate_vs_file1_%": pct(inter, len(ids1)),
            "keep_rate_vs_file2_%": pct(inter, len(ids2)),
        }

    # ---------- Verdict ----------
    blockers = (
        len(empty_text) > 0
        or len(placeholder) > 0
        or len(missing_type) > 0
        or len(missing_text) > 0
        or len(missing_id) > 0
    )

    # ---------- Print report (via log) ----------
    log("=" * 80)
    log("CHUNK VALIDATION REPORT")
    log("=" * 80)
    log(f"Input: {args.jsonl}")
    log(f"Total chunks: {len(chunks)}")

    log("\n[1] Type distribution")
    for k, v in types.most_common():
        log(f"  - {k}: {v}")

    log("\n[2] Hard blockers")
    log(f"  - Empty text chunks: {len(empty_text)}")
    log(f"  - Placeholder-only chunks: {len(placeholder)}")
    log(f"  - Missing id: {len(missing_id)} | Missing type: {len(missing_type)} | Missing text: {len(missing_text)} | Missing section_path: {len(missing_section)}")

    if empty_text[:10]:
        log(f"    Examples(empty): {empty_text[:10]}")
    if placeholder[:10]:
        log(f"    Examples(placeholder): {placeholder[:10]}")

    log("\n[3] Narrative length (after stripping [IMAGE:...])")
    if nar_lengths:
        log(f"  - Narrative count: {len(nar_lengths)}")
        log(f"  - Median: {median(nar_lengths)}")
        log(f"  - Quantiles: {q}")
        log(f"  - Short(<{args.short}): {len(nar_short_ids)} ({pct(len(nar_short_ids), len(nar_lengths)):.1f}%)")
        log(f"  - Long(>{args.long}): {len(nar_long_ids)} ({pct(len(nar_long_ids), len(nar_lengths)):.1f}%)")
        if nar_short_ids[:10]:
            log("    Examples(short):")
            for cid, L, sp in nar_short_ids[:10]:
                log(f"      * {cid} | len={L} | {sp}")
        if nar_long_ids[:5]:
            log("    Examples(long):")
            for cid, L, sp in nar_long_ids[:5]:
                log(f"      * {cid} | len={L} | {sp}")
    else:
        log("  (No narrative chunks found.)")

    log(f"\n[4] Fragmentation by section_path (warn if narrative chunks >= {args.frag})")
    log(f"  - Sections total: {len(sec_to_nar)}")
    log(f"  - Fragmented sections: {len(fragmented)}")
    for sp, n in fragmented[:15]:
        log(f"    * {n} chunks | {sp}")

    log("\n[5] Image handling checks")
    log(f"  - Narrative chunks still containing [IMAGE:...] markers: {len(img_marker_in_text)}")
    if img_marker_in_text[:10]:
        log(f"    Examples: {img_marker_in_text[:10]}")
    log(f"  - image_ref chunks without metadata.images: {len(imgref_no_images)}")
    if imgref_no_images[:10]:
        log(f"    Examples: {imgref_no_images[:10]}")
    log(f"  - Sections with dense image_ref (>=5): {len(imgref_dense)}")
    for sp, n in imgref_dense[:10]:
        log(f"    * {n} image_ref | {sp}")

    log("\n[6] Table coverage checks")
    if all_bids:
        for bid in all_bids:
            log(f"  - TABLE_BLOCK_{bid}: table={table_blocks_table.get(bid,0)}, table_row={table_blocks_row.get(bid,0)}")
    else:
        log("  (No table blocks detected in chunks.)")
    if table_issues:
        log("  Issues:")
        for t in table_issues:
            log(f"   - {t}")

    if stability:
        log("\n[7] ID stability (optional compare)")
        for k, v in stability.items():
            log(f"  - {k}: {v}")

    log("\n" + "=" * 80)
    if blockers:
        log("VERDICT: ❌ Not ready for embedding (hard blockers found). Fix above issues first.")
    else:
        log("VERDICT: ✅ Ready for embedding (no hard blockers).")
        log("Tips:")
        if len(nar_short_ids) / max(1, len(nar_lengths)) > 0.10:
            log("  - Consider merging short narrative chunks to improve semantic completeness.")
        if imgref_dense:
            log("  - Consider aggregating consecutive image-only paragraphs to reduce image_ref fragmentation.")
        if img_marker_in_text:
            log("  - Consider moving [IMAGE:...] markers into metadata.images only (avoid embedding noise).")
    log("=" * 80)

    # ---------- Save report ----------
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        # helpful confirmation
        log(f"\n[Saved] Report written to: {args.report}")

if __name__ == "__main__":
    main()
