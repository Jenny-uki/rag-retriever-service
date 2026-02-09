# 02_chunk_v3.py
# 改进点（相对 v2）：
# 1) 适配“清洗 MD 只有一级标题”的场景：层级完全基于标题文本编号 infer_level（而非 # 的数量）
# 2) 图片“双轨制”：
#    - 文本 chunk 的 metadata.images 挂靠图片（回答时可随文本一起返回）
#    - 纯图片段额外生成 image_ref chunk（便于用户直接找图/找章节图）
# 3) 表格“双表示”：table（整表，可渲染）+ table_row（行级检索）；并跳过全空行
# 4) 过滤明显占位/无效文本（如“未收集到相关信息”）

import re, os, json, html
from pathlib import Path
from typing import List, Dict, Any, Tuple
import argparse

HEADING_RE = re.compile(r"^(#+)\s*(.+?)\s*$")
TABLE_MARK_RE = re.compile(r"^\[TABLE_BLOCK_(\d+)\]\s*$")
IMAGE_MARK_RE = re.compile(r"\[IMAGE:([^\]]+)\]")
PLACEHOLDER_RE = re.compile(r"未收集到相关信息")

CN_NUM = "一二三四五六七八九十百"

def parse_html_table(table_html: str) -> Tuple[List[str], List[Dict[str,str]]]:
    """轻量 HTML table 解析（不依赖 lxml/bs4）"""
    trs = re.findall(r"<tr[\s\S]*?</tr>", table_html, flags=re.IGNORECASE)
    grid = []
    for tr in trs:
        cells = re.findall(r"<t[hd][^>]*>([\s\S]*?)</t[hd]>", tr, flags=re.IGNORECASE)
        cleaned = []
        for c in cells:
            c = re.sub(r"<[^>]+>", "", c)
            c = html.unescape(c)
            c = re.sub(r"\s+", " ", c).strip()
            cleaned.append(c)
        if cleaned:
            grid.append(cleaned)

    if not grid:
        return [], []

    header = grid[0]
    data_rows = grid[1:] if len(grid) > 1 else []

    ncol = len(header)
    rows: List[Dict[str,str]] = []
    for r in data_rows:
        r2 = (r + [""] * ncol)[:ncol]
        rows.append({(header[i] if header[i] else f"col_{i}"): r2[i] for i in range(ncol)})

    return header, rows

def infer_level(title: str) -> int:
    """标题文本编号层级推断（适配 MD 只有一级标题）"""
    s = title.strip()
    if re.match(rf"^[{CN_NUM}]+、", s):
        return 1
    if re.match(rf"^[（(][{CN_NUM}]+[)）]", s):
        return 2
    if re.match(r"^\d+\.", s):
        return 3
    if re.match(r"^[（(]\d+[)）]", s):
        return 4
    if re.match(r"^\d+\s+\S+", s):
        return 3
    return 3

def build_heading_path(stack: List[Tuple[int,str]]) -> str:
    return " > ".join([t for (_, t) in stack])

def normalize_plain(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^[\-\•\*]+\s*", "", t)
    return t

def split_by_paragraph(text: str, max_chars: int) -> List[str]:
    """优先按段落边界切分；超长段落再硬切"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paras:
        if not cur:
            if len(p) <= max_chars:
                cur = p
            else:
                for i in range(0, len(p), max_chars):
                    part = p[i:i+max_chars].strip()
                    if part:
                        chunks.append(part)
        else:
            if len(cur) + 2 + len(p) <= max_chars:
                cur = cur + "\n\n" + p
            else:
                chunks.append(cur.strip())
                cur = ""
                if len(p) <= max_chars:
                    cur = p
                else:
                    for i in range(0, len(p), max_chars):
                        part = p[i:i+max_chars].strip()
                        if part:
                            chunks.append(part)
    if cur.strip():
        chunks.append(cur.strip())
    return chunks

def chunk_document(md_text: str, table_list: List[str], max_chars: int = 900, min_chars: int = 150) -> List[Dict[str, Any]]:
    lines = md_text.splitlines()
    stack: List[Tuple[int,str]] = []

    chunks: List[Dict[str,Any]] = []
    nar_i = tbl_i = row_i = img_i = 0

    buffer_text: List[str] = []
    buffer_images: List[str] = []
    pending_image_only: List[str] = []

    def dedupe_keep_order(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def flush_text():
        nonlocal nar_i, buffer_text, buffer_images, pending_image_only
        if not buffer_text:
            return

        raw = "\n".join(buffer_text).strip()
        imgs = list(buffer_images)

        buffer_text = []
        buffer_images = []

        plain = IMAGE_MARK_RE.sub("", raw).strip()
        if PLACEHOLDER_RE.search(plain):
            # 纯占位则丢弃
            probe = normalize_plain(PLACEHOLDER_RE.sub("", plain))
            if len(probe) < 10:
                return

        if not plain:
            # 没有正文但有图，先暂存为 image-only
            pending_image_only.extend(imgs)
            return

        parts = split_by_paragraph(plain, max_chars=max_chars)
        for idx, part in enumerate(parts):
            chunk = {
                "id": f"nar_{nar_i}",
                "type": "narrative",
                "section_path": build_heading_path(stack),
                "text": part.strip(),
                "metadata": {
                    "source": "cleaned_md",
                    "images": []
                }
            }
            if idx == 0:
                combined = pending_image_only + imgs
                pending_image_only = []
                chunk["metadata"]["images"] = dedupe_keep_order(combined)

            nar_i += 1
            chunks.append(chunk)

    def flush_image_only(reason: str):
        nonlocal img_i, pending_image_only
        if not pending_image_only:
            return
        images = dedupe_keep_order(pending_image_only)
        pending_image_only = []

        sp = build_heading_path(stack)
        text = f"[IMAGE_REF] 本段包含 {len(images)} 张图片。"
        if sp:
            text = sp + "\n\n" + text

        chunks.append({
            "id": f"img_{img_i}",
            "type": "image_ref",
            "section_path": sp,
            "text": text,
            "metadata": {
                "source": "cleaned_md",
                "images": images,
                "reason": reason
            }
        })
        img_i += 1

    def add_table(table_idx: int):
        nonlocal tbl_i, row_i
        if table_idx < 0 or table_idx >= len(table_list):
            return
        table_html = table_list[table_idx]
        cols, rows = parse_html_table(table_html)
        sp = build_heading_path(stack)

        preview_cols = [c for c in cols if c][:8]
        table_text = "[TABLE] 列: " + (", ".join(preview_cols) if preview_cols else "未知")
        if sp:
            table_text = sp + "\n\n" + table_text

        chunks.append({
            "id": f"tbl_{tbl_i}",
            "type": "table",
            "section_path": sp,
            "text": table_text,
            "metadata": {
                "source": "tables_raw_v2",
                "table_block_id": table_idx,
                "table_html": table_html,
                "n_rows": len(rows),
                "columns": cols
            }
        })
        tbl_i += 1

        for ridx, r in enumerate(rows):
            pairs = []
            for k, v in r.items():
                if v:
                    pairs.append(f"{k}:{v}")
            if not pairs:
                continue  # 跳过全空行

            row_text = "；".join(pairs)
            if sp:
                row_text = sp + "\n\n" + row_text

            chunks.append({
                "id": f"row_{row_i}",
                "type": "table_row",
                "section_path": sp,
                "text": row_text,
                "metadata": {
                    "source": "tables_raw_v2",
                    "table_block_id": table_idx,
                    "row_index": ridx
                }
            })
            row_i += 1

    for line in lines:
        hm = HEADING_RE.match(line)
        if hm:
            flush_text()
            flush_image_only("before_heading")
            title = hm.group(2).strip()
            lvl = infer_level(title)
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, title))
            continue

        tm = TABLE_MARK_RE.match(line.strip())
        if tm:
            flush_text()
            flush_image_only("before_table")
            add_table(int(tm.group(1)))
            continue

        imgs = IMAGE_MARK_RE.findall(line)
        if imgs:
            stripped = IMAGE_MARK_RE.sub("", line).strip()
            if stripped:
                buffer_text.append(stripped)
                buffer_images.extend(imgs)
            else:
                if buffer_text:
                    buffer_images.extend(imgs)
                else:
                    pending_image_only.extend(imgs)
            continue

        if line.strip():
            buffer_text.append(line.rstrip())
        else:
            if buffer_text:
                buffer_text.append("")

    flush_text()
    flush_image_only("eof")
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="./out/cleaned5_with_table_marks.md")
    ap.add_argument("--tables", default="./out/tables_raw_v2.json")
    ap.add_argument("--out", default="./out/chunks_v6.jsonl")
    ap.add_argument("--max_chars", type=int, default=900)
    ap.add_argument("--min_chars", type=int, default=150)
    args = ap.parse_args()

    md_text = Path(args.md).read_text(encoding="utf-8")
    table_list = json.loads(Path(args.tables).read_text(encoding="utf-8"))

    chunks = chunk_document(md_text, table_list, max_chars=args.max_chars, min_chars=args.min_chars)

    with open(args.out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Wrote {len(chunks)} chunks -> {args.out}")

if __name__ == "__main__":
    main()
