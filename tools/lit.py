#!/usr/bin/env python3
"""Agent-first CLI for Literature-Vault (pure Python 3 standard library).

Commands:
  index       Build/update Literature/catalog.jsonl and Literature/pdf-manifest.jsonl
  search      Search notes and Q&A cards with section pointers (low-token output)
  read        Read a note's digest/outline or slice specific sections (--sec method,limits)
  ask         Create a project-agnostic research question in Literature/Questions/
  questions   List open/answered research questions prioritized P0 -> P2
  answer      Record literature research findings into an open question card
  check       Run math syntax, YAML schema, project-name purity, and asset/link checks
  pdf-status  Compare local Papers/01..04 PDFs against Literature/pdf-manifest.jsonl
  pdf-serve   Serve local Papers/01..04 over LAN HTTP for bidirectional PDF sync
  pdf-sync    Bidirectionally sync missing PDFs with LAN peer (192.168.3.58 <-> 192.168.3.9)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.server
import json
import os
import re
import shutil
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
LIT_DIR = ROOT / "Literature"
QUESTIONS_DIR = LIT_DIR / "Questions"
CATALOG_PATH = LIT_DIR / "catalog.jsonl"
PDF_MANIFEST_PATH = LIT_DIR / "pdf-manifest.jsonl"
LOCAL_CFG_PATH = ROOT / ".lit.local.json"

TOPIC_DIRS = (
    "01-传统飞行器设计",
    "02-生成式设计",
    "03-神经网络",
    "04-势流与可微伴随",
)
PAPER_SUBDIRS = TOPIC_DIRS + ("_inbox",)
KNOWN_LAN_IPS = ("192.168.3.58", "192.168.3.9")
DEFAULT_PORT = 8765
DEFAULT_PAPERS_DIR = Path("D:/3D/Projects/Papers")

FORBIDDEN_PROJECT_RE = re.compile(
    r"(GRASS-plane|\bGRASS\b|freeAss|DPanel|机翼生成器)", re.IGNORECASE
)

SLOT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "positioning": ("一句话定位", "一句话理解", "核心定位", "核心结论"),
    "problem": ("问题", "动机", "背景", "切入点", "区别"),
    "method": ("方法", "理论", "模型", "架构", "公式", "算法", "推导", "机制", "设计", "分解", "生成"),
    "errata": ("实现细节", "超参", "勘误", "数值", "稳定性", "工程细节"),
    "experiments": ("实验", "结果", "算例", "验证", "数据", "评测", "定量", "消融", "基准"),
    "contributions": ("贡献", "原则", "要点"),
    "limits": ("局限", "边界", "启发", "缺点", "风险", "未解决", "开放前沿"),
    "links": ("关联", "脉络", "相关文献", "导航", "索引"),
}

YAML_BLOCK_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
EMBED_RE = re.compile(r"!\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")
FENCE_RE = re.compile(r"^\s*(?:>\s*)?(`{3,}|~{3,})")


# ---------------------------------------------------------------------------
# Configuration & LAN helpers
# ---------------------------------------------------------------------------

def load_local_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "papers_dir": str(DEFAULT_PAPERS_DIR),
        "port": DEFAULT_PORT,
        "peer": None,
    }
    if LOCAL_CFG_PATH.exists():
        try:
            user_cfg = json.loads(LOCAL_CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(user_cfg, dict):
                cfg.update(user_cfg)
        except Exception as exc:
            print(f"[warn] Failed to parse {LOCAL_CFG_PATH}: {exc}", file=sys.stderr)
    return cfg


def get_local_ipv4s() -> set[str]:
    ips: set[str] = set()
    try:
        _, _, host_ips = socket.gethostbyname_ex(socket.gethostname())
        ips.update(host_ips)
    except Exception:
        pass
    for probe in ("192.168.3.1", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 80))
                ips.add(s.getsockname()[0])
        except Exception:
            pass
    return ips


def resolve_peer(explicit_peer: str | None, cfg: dict[str, Any]) -> str:
    peer = explicit_peer or cfg.get("peer")
    port = int(cfg.get("port", DEFAULT_PORT))
    if peer:
        return peer if ":" in peer else f"{peer}:{port}"
    local_ips = get_local_ipv4s()
    for candidate in KNOWN_LAN_IPS:
        if candidate not in local_ips:
            return f"{candidate}:{port}"
    return f"{KNOWN_LAN_IPS[0]}:{port}"


def resolve_topic_prefix(topic_arg: str | None) -> str | None:
    if not topic_arg:
        return None
    t = topic_arg.strip()
    for td in TOPIC_DIRS:
        if td.startswith(t) or t in td:
            return td
    return t


# ---------------------------------------------------------------------------
# Lightweight YAML & Markdown Note Parser
# ---------------------------------------------------------------------------

def parse_yaml_frontmatter(text: str) -> tuple[dict[str, Any], int]:
    """Return (frontmatter_dict, body_char_offset)."""
    m = YAML_BLOCK_RE.match(text)
    if not m:
        return {}, 0
    raw_yaml = m.group(1)
    data: dict[str, Any] = {}
    current_list_key: str | None = None
    for line in raw_yaml.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        list_m = re.match(r"^\s+-\s+(.*)$", line)
        if list_m and current_list_key is not None:
            item = list_m.group(1).strip().strip('"').strip("'")
            if item:
                data.setdefault(current_list_key, []).append(item)
            continue
        kv_m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if kv_m:
            key, val = kv_m.group(1), kv_m.group(2).strip()
            if not val:
                data[key] = []
                current_list_key = key
            elif val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                items = [
                    x.strip().strip('"').strip("'")
                    for x in inner.split(",")
                    if x.strip()
                ]
                data[key] = items
                current_list_key = None
            else:
                unquoted = val.strip('"').strip("'")
                if unquoted.lower() in ("null", "none", "~"):
                    data[key] = None
                elif unquoted.isdigit():
                    data[key] = int(unquoted)
                else:
                    data[key] = unquoted
                current_list_key = None
    return data, m.end()


def classify_heading_slots(heading_title: str) -> list[str]:
    slots: list[str] = []
    lower = heading_title.lower()
    for slot, kws in SLOT_KEYWORDS.items():
        if any(kw.lower() in lower for kw in kws):
            slots.append(slot)
    return slots


def parse_note(path: Path, papers_dir: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    fm, body_offset = parse_yaml_frontmatter(raw)
    lines = raw.splitlines()
    fm_end_line = raw[:body_offset].count("\n")

    # Parse abstract callout & top-level sections (# / ## outside code fences)
    in_fence: str | None = None
    headings: list[dict[str, Any]] = []
    abstract_lines: list[str] = []
    in_abstract = False

    for idx in range(fm_end_line, len(lines)):
        line = lines[idx]
        lineno = idx + 1
        fence_m = FENCE_RE.match(line)
        if fence_m:
            ch = fence_m.group(1)[0]
            in_fence = ch if in_fence is None else (None if in_fence == ch else in_fence)
            continue
        if in_fence is not None:
            continue

        if re.match(r"^>\s*\[!(?:abstract|summary)\]", line, re.IGNORECASE):
            in_abstract = True
            continue
        if in_abstract:
            if line.startswith(">"):
                cleaned = re.sub(r"^>\s?", "", line).strip()
                if cleaned:
                    abstract_lines.append(cleaned)
                continue
            else:
                in_abstract = False

        hm = re.match(r"^(#{1,2})\s+(.+?)\s*$", line)
        if hm:
            level = len(hm.group(1))
            htitle = hm.group(2).strip()
            # Skip title echo H1 right at top if identical to note title
            if level == 1 and not headings and htitle.lower().rstrip(".") == str(fm.get("title") or path.stem).lower().rstrip("."):
                continue
            headings.append(
                {
                    "level": level,
                    "title": htitle,
                    "start": lineno,
                    "end": len(lines),
                    "slots": classify_heading_slots(htitle),
                }
            )

    for i in range(len(headings) - 1):
        headings[i]["end"] = headings[i + 1]["start"] - 1

    # Extract one_liner
    one_liner = str(fm.get("one_liner") or "").strip()
    if not one_liner:
        for h in headings:
            if "positioning" in h["slots"]:
                sec_lines = [
                    ln.strip()
                    for ln in lines[h["start"] : h["end"]]
                    if ln.strip() and not ln.strip().startswith("---")
                ]
                joined = " ".join(sec_lines)
                joined = re.sub(r"\*\*(.*?)\*\*", r"\1", joined)
                joined = re.sub(r"\s+", " ", joined).strip()
                if joined:
                    one_liner = joined
                    break
    if not one_liner and abstract_lines:
        joined = " ".join(abstract_lines)
        one_liner = joined[:200] + ("…" if len(joined) > 200 else "")

    # Extract canonical Papers/<topic>/<file>.pdf relative path if present
    src_str = str(fm.get("source") or "").replace("\\", "/")
    pdf_rel: str | None = None
    m_pdf = re.search(r"Papers/((?:0[1-4]-[^/\"']+|_inbox)/[^\"']+\.pdf)", src_str, re.IGNORECASE)
    if m_pdf:
        pdf_rel = m_pdf.group(1)

    authors = fm.get("authors")
    if isinstance(authors, str):
        authors_list = [a.strip() for a in re.split(r"[;,]", authors) if a.strip()]
    elif isinstance(authors, list):
        authors_list = [str(a) for a in authors]
    else:
        authors_list = []

    tags = fm.get("tags")
    tags_list = [str(t) for t in tags] if isinstance(tags, list) else ([str(tags)] if tags else [])

    return {
        "id": str(fm.get("id") or ""),
        "title": str(fm.get("title") or path.stem),
        "path": path.relative_to(ROOT).as_posix(),
        "topic": path.parent.name,
        "year": fm.get("year"),
        "authors": authors_list,
        "venue": fm.get("venue"),
        "status": str(fm.get("status") or "unknown"),
        "doi": fm.get("doi"),
        "arxiv": fm.get("arxiv"),
        "url": fm.get("url"),
        "code": fm.get("code"),
        "pdf": pdf_rel,
        "pdf_local": bool(pdf_rel and (papers_dir / pdf_rel).exists()),
        "tags": tags_list,
        "one_liner": one_liner,
        "lines": len(lines),
        "sections": [
            {
                "title": h["title"],
                "start": h["start"],
                "end": h["end"],
                "slots": h["slots"],
            }
            for h in headings
        ],
    }


def make_stable_id(entry: dict[str, Any], used_ids: set[str]) -> str:
    if entry.get("id") and entry["id"] not in used_ids:
        used_ids.add(entry["id"])
        return entry["id"]

    # First author surname
    author_part = ""
    if entry["authors"]:
        first_author = entry["authors"][0]
        tokens = re.findall(r"[A-Za-z\u4e00-\u9fff]+", first_author)
        if tokens:
            author_part = tokens[-1].lower() if tokens[-1].isascii() else tokens[0]

    year_part = str(entry["year"]) if entry.get("year") else ""

    stop = {"a", "an", "the", "of", "for", "in", "on", "to", "via", "with", "and", "from", "by", "using", "towards", "toward", "based"}
    title_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", Path(entry["path"]).stem)
        if w.lower() not in stop and len(w) >= 2
    ]
    kw_part = "-".join(title_words[:2]) if title_words else "note"

    parts = [p for p in (author_part, year_part, kw_part) if p]
    base = "-".join(parts)[:42].strip("-") or "note"
    candidate = base
    n = 2
    while candidate in used_ids:
        candidate = f"{base}-{n}"
        n += 1
    used_ids.add(candidate)
    return candidate


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Subcommand: index
# ---------------------------------------------------------------------------

def build_catalog(papers_dir: Path, write_disk: bool = True) -> list[dict[str, Any]]:
    note_paths: list[Path] = []
    for td in TOPIC_DIRS:
        tdir = LIT_DIR / td
        if tdir.exists():
            note_paths.extend(sorted(tdir.glob("*.md")))

    used_ids: set[str] = set()
    catalog: list[dict[str, Any]] = []
    for p in note_paths:
        entry = parse_note(p, papers_dir)
        entry["id"] = make_stable_id(entry, used_ids)
        catalog.append(entry)

    if write_disk:
        # Write catalog.jsonl (strip machine-local pdf_local boolean for clean Git diffs)
        lines_out: list[str] = []
        for entry in catalog:
            disk_entry = {k: v for k, v in entry.items() if k != "pdf_local"}
            lines_out.append(json.dumps(disk_entry, ensure_ascii=False))
        CATALOG_PATH.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

        # Monotonically merge pdf-manifest.jsonl
        manifest_map: dict[str, dict[str, Any]] = {}
        if PDF_MANIFEST_PATH.exists():
            for line in PDF_MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    manifest_map[obj["relpath"]] = obj

        note_by_pdf = {e["pdf"]: e["path"] for e in catalog if e.get("pdf")}
        for pdf_rel, npath in note_by_pdf.items():
            rec = manifest_map.setdefault(
                pdf_rel,
                {"relpath": pdf_rel, "sha256": None, "size": None, "note": npath},
            )
            rec["note"] = npath

        # Scan local Papers/{01..04,_inbox} strictly
        if papers_dir.exists():
            for sub in PAPER_SUBDIRS:
                sdir = papers_dir / sub
                if not sdir.exists():
                    continue
                for pdf_file in sorted(sdir.rglob("*.pdf")):
                    rel = pdf_file.relative_to(papers_dir).as_posix()
                    st = pdf_file.stat()
                    prev = manifest_map.get(rel)
                    if prev and prev.get("size") == st.st_size and prev.get("sha256"):
                        sha = prev["sha256"]
                    else:
                        sha = sha256_file(pdf_file)
                    manifest_map[rel] = {
                        "relpath": rel,
                        "sha256": sha,
                        "size": st.st_size,
                        "note": note_by_pdf.get(rel, prev.get("note") if prev else None),
                    }

        manifest_lines = [
            json.dumps(manifest_map[k], ensure_ascii=False)
            for k in sorted(manifest_map)
        ]
        PDF_MANIFEST_PATH.write_text(
            ("\n".join(manifest_lines) + "\n") if manifest_lines else "",
            encoding="utf-8",
        )
    return catalog


def load_or_build_catalog(papers_dir: Path) -> list[dict[str, Any]]:
    if CATALOG_PATH.exists():
        entries = []
        for line in CATALOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                obj["pdf_local"] = bool(obj.get("pdf") and (papers_dir / obj["pdf"]).exists())
                entries.append(obj)
        return entries
    return build_catalog(papers_dir, write_disk=False)


def cmd_index(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    papers_dir = Path(args.papers_dir or cfg["papers_dir"])
    catalog = build_catalog(papers_dir, write_disk=True)
    manifest_count = (
        sum(1 for ln in PDF_MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
        if PDF_MANIFEST_PATH.exists()
        else 0
    )
    local_pdfs = sum(1 for e in catalog if e["pdf_local"])
    print(
        f"Indexed {len(catalog)} notes -> {CATALOG_PATH.relative_to(ROOT).as_posix()}\n"
        f"Tracked {manifest_count} PDF entries ({local_pdfs} present locally) -> {PDF_MANIFEST_PATH.relative_to(ROOT).as_posix()}"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: search
# ---------------------------------------------------------------------------

def tokenize_query(query: str) -> list[str]:
    tokens: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]+", query.lower()):
        if part.isascii():
            if len(part) >= 2:
                tokens.append(part)
        else:
            tokens.append(part)
            if len(part) >= 4:
                for i in range(len(part) - 1):
                    tokens.append(part[i : i + 2])
    return list(dict.fromkeys(tokens))


def score_entry(entry: dict[str, Any], tokens: list[str], raw_query: str) -> float:
    title = (entry.get("title") or "").lower()
    nid = (entry.get("id") or "").lower()
    tags = " ".join(entry.get("tags") or []).lower()
    one = (entry.get("one_liner") or "").lower()
    secs = " ".join(s["title"] for s in entry.get("sections") or []).lower()
    authors = " ".join(entry.get("authors") or []).lower()

    score = 0.0
    q_low = raw_query.strip().lower()
    if q_low and q_low in title:
        score += 18.0
    if q_low and q_low in one:
        score += 10.0

    for tok in tokens:
        w = 1.0 if (not tok.isascii() and len(tok) == 2 and len(raw_query) >= 4) else 2.5
        if tok in nid:
            score += 4.0 * w
        if tok in title:
            score += 5.0 * w
        if tok in tags:
            score += 3.5 * w
        if tok in one:
            score += 2.5 * w
        if tok in secs:
            score += 1.2 * w
        if tok in authors:
            score += 2.0 * w
    return score


def cmd_search(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    papers_dir = Path(cfg["papers_dir"])
    catalog = load_or_build_catalog(papers_dir)
    topic_filter = resolve_topic_prefix(args.topic)
    tokens = tokenize_query(args.query)

    results: list[tuple[float, dict[str, Any], list[str]]] = []
    for entry in catalog:
        if topic_filter and entry["topic"] != topic_filter:
            continue
        if args.status and entry["status"] != args.status:
            continue
        sc = score_entry(entry, tokens, args.query)
        snippets: list[str] = []
        if args.fulltext or sc == 0:
            fpath = ROOT / entry["path"]
            if fpath.exists():
                body_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                body_hits = 0
                for lno, ln in enumerate(body_lines, 1):
                    ln_low = ln.lower()
                    matched = [t for t in tokens if len(t) >= 2 and t in ln_low]
                    if len(matched) >= max(1, min(2, len(tokens))):
                        body_hits += 1
                        if len(snippets) < 2:
                            snippets.append(f"L{lno}: {ln.strip()[:140]}")
                if args.fulltext and body_hits:
                    sc += min(12.0, body_hits * 1.2)
        if sc > 0:
            results.append((sc, entry, snippets))

    results.sort(key=lambda x: (-x[0], x[1]["path"]))
    top_results = results[: args.top]

    # Also check Questions/ for matching open/answered Q&A cards
    qa_hits: list[dict[str, Any]] = []
    if QUESTIONS_DIR.exists():
        for qf in sorted(QUESTIONS_DIR.glob("Q-*.md")):
            raw = qf.read_text(encoding="utf-8", errors="replace")
            qfm, _ = parse_yaml_frontmatter(raw)
            qtext = raw.lower()
            qhits = sum(1 for t in tokens if t in qtext)
            if qhits > 0:
                qa_hits.append(
                    {
                        "qid": qfm.get("qid") or qf.stem,
                        "status": qfm.get("status", "open"),
                        "priority": qfm.get("priority", "P1"),
                        "title": qfm.get("title") or qf.stem,
                        "path": qf.relative_to(ROOT).as_posix(),
                        "hits": qhits,
                    }
                )
        qa_hits.sort(key=lambda x: -x["hits"])

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "matches": [
                        {"score": round(sc, 2), **entry, "snippets": snips}
                        for sc, entry, snips in top_results
                    ],
                    "questions": qa_hits[:5],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not top_results and not qa_hits:
        print(f"No matches for '{args.query}'. Consider filing a question via: python tools/lit.py ask ...")
        return 0

    print(f"=== Literature Matches ({len(top_results)} of {len(results)}) ===")
    for rank, (sc, e, snips) in enumerate(top_results, 1):
        yr = e.get("year") or "?"
        st = e.get("status") or "?"
        pdf_tag = f"PDF:{'local' if e['pdf_local'] else 'manifest'}" if e.get("pdf") else "PDF:none"
        code_tag = f" | Code:{e['code']}" if e.get("code") else ""
        print(f"{rank}. [{e['id']}] {e['title']} ({yr}, {st}) [{e['topic']}] ({pdf_tag}{code_tag})")
        print(f"   Path: {e['path']}")
        if e.get("one_liner"):
            print(f"   定位: {e['one_liner']}")
        sec_summ = ", ".join(
            f"{s['title']}[L{s['start']}-{s['end']}]" for s in (e.get("sections") or [])[:7]
        )
        if sec_summ:
            print(f"   章节: {sec_summ}")
        for sn in snips:
            print(f"   命中: {sn}")

    if qa_hits:
        print(f"\n=== Matching Q&A Cards ({len(qa_hits[:5])}) ===")
        for q in qa_hits[:5]:
            print(f"- [{q['qid']}] ({q['status']}, {q['priority']}) {q['title']} -> {q['path']}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: read
# ---------------------------------------------------------------------------

def find_note_entry(target: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    t_low = target.strip().lower()
    for e in catalog:
        if e["id"].lower() == t_low or Path(e["path"]).stem.lower() == t_low or e["path"].lower() == t_low:
            return e
    scored = []
    for e in catalog:
        if t_low in e["id"].lower() or t_low in e["title"].lower() or t_low in e["path"].lower():
            scored.append((len(e["title"]), e))
    if scored:
        scored.sort(key=lambda x: x[0])
        return scored[0][1]
    return None


def cmd_read(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    catalog = load_or_build_catalog(Path(cfg["papers_dir"]))
    entry = find_note_entry(args.target, catalog)
    if not entry:
        print(f"Note not found: '{args.target}'. Run `python tools/lit.py search ...` first.", file=sys.stderr)
        return 1

    fpath = ROOT / entry["path"]
    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()

    if args.lines:
        m = re.match(r"^(\d+)-(\d+)$", args.lines.strip())
        if not m:
            print("--lines must be START-END (e.g. 40-120)", file=sys.stderr)
            return 1
        s, end = max(1, int(m.group(1))), min(len(lines), int(m.group(2)))
        print(f"# [{entry['id']}] {entry['title']} (L{s}-L{end} of {len(lines)})")
        for idx in range(s - 1, end):
            print(f"{idx+1:4d} | {lines[idx]}")
        return 0

    if not args.sec:
        # Print low-token Digest + Section Table of Contents
        print(f"# [{entry['id']}] {entry['title']}")
        print(f"- Path: {entry['path']} ({len(lines)} lines)")
        print(f"- Topic: {entry['topic']} | Year: {entry.get('year')} | Status: {entry.get('status')}")
        if entry.get("doi") or entry.get("arxiv") or entry.get("url"):
            print(f"- Ref: doi={entry.get('doi')} | arxiv={entry.get('arxiv')} | url={entry.get('url')}")
        if entry.get("code"):
            print(f"- Code: {entry['code']}")
        if entry.get("pdf"):
            print(f"- PDF: {entry['pdf']} (local={entry['pdf_local']})")
        if entry.get("one_liner"):
            print(f"\n## 一句话定位\n{entry['one_liner']}")
        print("\n## 章节目录 (使用 `--sec <slot_or_keyword>` 或 `--lines A-B` 按需切片)")
        for idx, s in enumerate(entry.get("sections") or [], 1):
            slots_str = f" (slots: {','.join(s['slots'])})" if s.get("slots") else ""
            print(f"  {idx}. L{s['start']}-L{s['end']}: {s['title']}{slots_str}")
        return 0

    req_specs = [x.strip().lower() for x in args.sec.split(",") if x.strip()]
    if "all" in req_specs:
        print("\n".join(lines))
        return 0

    selected: list[dict[str, Any]] = []
    for s in entry.get("sections") or []:
        stitle_low = s["title"].lower()
        sslots = [sl.lower() for sl in s.get("slots") or []]
        for req in req_specs:
            if (
                req in sslots
                or req in stitle_low
                or (req.isdigit() and stitle_low.startswith(f"{req}."))
            ):
                selected.append(s)
                break

    if not selected:
        print(f"No sections matched '{args.sec}' in [{entry['id']}]. Available sections:", file=sys.stderr)
        for s in entry.get("sections") or []:
            print(f"  - L{s['start']}-L{s['end']}: {s['title']} (slots: {','.join(s['slots'])})", file=sys.stderr)
        return 1

    print(f"# [{entry['id']}] {entry['title']} — Sliced Sections ({args.sec})")
    for s in selected:
        print(f"\n--- [L{s['start']}-L{s['end']}] ---\n")
        print("\n".join(lines[s["start"] - 1 : s["end"]]))
    return 0


# ---------------------------------------------------------------------------
# Subcommands: ask / questions / answer
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    ascii_words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if len(ascii_words) >= 2:
        return "-".join(ascii_words[:5])[:40]
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", text.strip()).strip("-")
    return cleaned[:28] or "question"


def cmd_ask(args: argparse.Namespace) -> int:
    body = args.body or ""
    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8")
    if not body.strip():
        print("Error: Provide --body or --body-file describing the scientific/algorithmic question.", file=sys.stderr)
        return 1

    leaked = FORBIDDEN_PROJECT_RE.findall(f"{args.title}\n{body}")
    if leaked:
        print(
            f"Error: Question contains personal project names {sorted(set(leaked))}. "
            "Translate the gap into a self-contained mathematical/physical/algorithmic specification.",
            file=sys.stderr,
        )
        return 1

    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    date_tag = today.strftime("%Y%m%d")
    slug = args.slug or slugify(args.title)
    qid = f"Q-{date_tag}-{slug}"
    qpath = QUESTIONS_DIR / f"{qid}.md"
    n = 2
    while qpath.exists():
        qid = f"Q-{date_tag}-{slug}-{n}"
        qpath = QUESTIONS_DIR / f"{qid}.md"
        n += 1

    topic = resolve_topic_prefix(args.topic) or "04-势流与可微伴随"
    checked = [x.strip() for x in (args.checked or "").split(",") if x.strip()]
    checked_yaml = (
        "\n" + "\n".join(f'  - "{c}"' for c in checked) if checked else " []"
    )

    content = (
        f"---\n"
        f'qid: "{qid}"\n'
        f'title: "{args.title.replace(chr(34), chr(39))}"\n'
        f'status: "open"\n'
        f'priority: "{args.priority}"\n'
        f'topic: "{topic}"\n'
        f"checked_notes:{checked_yaml}\n"
        f"resolved_by: []\n"
        f"created: {today.isoformat()}\n"
        f"updated: {today.isoformat()}\n"
        f"---\n\n"
        f"# {args.title}\n\n"
        f"## 1. 科学/工程问题与约束条件\n\n"
        f"{body.strip()}\n\n"
        f"## 2. 文献调研结论与推荐实现路径\n\n"
        f"> 待文献管理 Agent 定向寻源精读后回填（使用 `python tools/lit.py answer {qid} ...` 或直接编辑本节并将 `status` 改为 `answered`）。\n"
    )
    qpath.write_text(content, encoding="utf-8")
    print(f"Created question card: {qpath.relative_to(ROOT).as_posix()} (qid={qid})")
    return 0


def cmd_questions(args: argparse.Namespace) -> int:
    if not QUESTIONS_DIR.exists():
        print("No questions directory yet.")
        return 0
    topic_filter = resolve_topic_prefix(args.topic)
    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    stat_rank = {"open": 0, "answered": 1, "closed": 2}

    cards: list[dict[str, Any]] = []
    for qf in sorted(QUESTIONS_DIR.glob("Q-*.md")):
        raw = qf.read_text(encoding="utf-8", errors="replace")
        fm, _ = parse_yaml_frontmatter(raw)
        st = str(fm.get("status") or "open")
        tp = str(fm.get("topic") or "")
        if args.status != "all" and st != args.status:
            continue
        if topic_filter and tp != topic_filter:
            continue
        cards.append(
            {
                "qid": str(fm.get("qid") or qf.stem),
                "title": str(fm.get("title") or qf.stem),
                "status": st,
                "priority": str(fm.get("priority") or "P1"),
                "topic": tp,
                "resolved_by": fm.get("resolved_by") or [],
                "updated": str(fm.get("updated") or ""),
                "path": qf.relative_to(ROOT).as_posix(),
            }
        )

    cards.sort(key=lambda c: (stat_rank.get(c["status"], 9), prio_rank.get(c["priority"], 9), c["qid"]))
    if args.json:
        print(json.dumps(cards, ensure_ascii=False, indent=2))
        return 0

    if not cards:
        print(f"No questions matching status='{args.status}'.")
        return 0

    print(f"=== Literature Questions ({len(cards)}) ===")
    for c in cards:
        res = f" | resolved_by: {', '.join(c['resolved_by'])}" if c["resolved_by"] else ""
        print(f"- [{c['qid']}] ({c['priority']}, {c['status']}, {c['topic']}) {c['title']}{res}")
        print(f"  Path: {c['path']}")
    return 0


def cmd_answer(args: argparse.Namespace) -> int:
    target_qid = args.qid.strip()
    qpath = QUESTIONS_DIR / (target_qid if target_qid.endswith(".md") else f"{target_qid}.md")
    if not qpath.exists():
        matches = list(QUESTIONS_DIR.glob(f"*{target_qid}*.md")) if QUESTIONS_DIR.exists() else []
        if len(matches) == 1:
            qpath = matches[0]
        else:
            print(f"Question card not found: {target_qid}", file=sys.stderr)
            return 1

    summary = args.summary or ""
    if args.summary_file:
        summary = Path(args.summary_file).read_text(encoding="utf-8")
    if not summary.strip():
        print("Error: Provide --summary or --summary-file with the synthesized answer.", file=sys.stderr)
        return 1

    leaked = FORBIDDEN_PROJECT_RE.findall(summary)
    if leaked:
        print(f"Error: Answer contains personal project names {sorted(set(leaked))}.", file=sys.stderr)
        return 1

    raw = qpath.read_text(encoding="utf-8")
    today = dt.date.today().isoformat()
    notes = [x.strip() for x in (args.notes or "").split(",") if x.strip()]

    raw = re.sub(r'^status:\s*".*?"', f'status: "{args.status}"', raw, count=1, flags=re.M)
    raw = re.sub(r"^updated:\s*.*$", f"updated: {today}", raw, count=1, flags=re.M)
    if notes:
        notes_yaml = "resolved_by:\n" + "\n".join(f'  - "{n}"' for n in notes)
        raw = re.sub(r"^resolved_by:\s*(?:\[.*?\]|(?:\r?\n\s+-\s+.*)+)", notes_yaml, raw, count=1, flags=re.M)

    sec2_header = "## 2. 文献调研结论与推荐实现路径"
    if sec2_header in raw:
        prefix = raw.split(sec2_header, 1)[0]
        links_block = ""
        if notes:
            links_block = "\n\n**关联入库笔记：** " + " · ".join(f"[[{n}]]" for n in notes)
        raw = f"{prefix}{sec2_header}\n\n{summary.strip()}{links_block}\n"
    else:
        raw = raw.rstrip() + f"\n\n{sec2_header}\n\n{summary.strip()}\n"

    qpath.write_text(raw, encoding="utf-8")
    print(f"Updated {qpath.relative_to(ROOT).as_posix()} -> status={args.status}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: check (Deterministic Vault Sensor)
# ---------------------------------------------------------------------------

def cmd_check(args: argparse.Namespace) -> int:
    # 1. Run Obsidian math check
    sys.path.insert(0, str(ROOT / "tools"))
    import check_obsidian_math  # type: ignore

    md_files = sorted(p for p in ROOT.rglob("*.md") if ".git" not in p.parts)
    math_errors: list[str] = []
    math_blocks = 0
    for p in md_files:
        errs, cnt = check_obsidian_math.inspect(p)
        math_errors.extend(errs)
        math_blocks += cnt

    # 2. Check schema, purity, one-liner, assets, and wikilinks
    schema_errors: list[str] = []
    purity_errors: list[str] = []
    asset_errors: list[str] = []
    broken_links: list[str] = []

    all_md_stems = {p.stem for p in md_files}
    cfg = load_local_config()
    papers_dir = Path(cfg["papers_dir"])

    topic_notes: list[Path] = []
    for td in TOPIC_DIRS:
        tdir = LIT_DIR / td
        if tdir.exists():
            topic_notes.extend(sorted(tdir.glob("*.md")))

    for p in topic_notes:
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        fm, _ = parse_yaml_frontmatter(raw)
        if not fm:
            schema_errors.append(f"{rel}: Missing YAML frontmatter")
            continue
        for req_key in ("title", "status", "source", "tags"):
            if not fm.get(req_key):
                schema_errors.append(f"{rel}: Missing required frontmatter field '{req_key}'")

        entry = parse_note(p, papers_dir)
        if not entry["one_liner"]:
            schema_errors.append(f"{rel}: Missing '# 一句话定位' or abstract fallback")

        leaks = FORBIDDEN_PROJECT_RE.findall(raw)
        if leaks:
            purity_errors.append(f"{rel}: Contains forbidden personal project name(s): {sorted(set(leaks))}")

        # Strip code blocks before checking embeds/links
        no_code = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
        for em in EMBED_RE.finditer(no_code):
            target = em.group(1).strip()
            if target.startswith("http"):
                continue
            cand1 = LIT_DIR / target
            cand2 = p.parent / target
            if not cand1.exists() and not cand2.exists():
                asset_errors.append(f"{rel}: Missing embedded asset '![[{target}]]'")

        for lm in WIKILINK_RE.finditer(no_code):
            target = lm.group(1).strip().replace("\\", "")
            if not target:
                continue
            t_stem = Path(target).stem if "/" in target else target
            if t_stem not in all_md_stems and not (ROOT / target).exists() and not (ROOT / f"{target}.md").exists():
                broken_links.append(f"{rel} -> [[{target}]]")

    # Also check Questions purity
    if QUESTIONS_DIR.exists():
        for qf in sorted(QUESTIONS_DIR.glob("Q-*.md")):
            raw = qf.read_text(encoding="utf-8", errors="replace")
            leaks = FORBIDDEN_PROJECT_RE.findall(raw)
            if leaks:
                purity_errors.append(f"{qf.relative_to(ROOT).as_posix()}: Contains project name(s): {sorted(set(leaks))}")

    for err in math_errors + schema_errors + purity_errors + asset_errors:
        print(f"[ERROR] {err}")

    if broken_links:
        if args.strict_links:
            for bl in broken_links:
                print(f"[ERROR] Broken wikilink: {bl}")
        else:
            print(f"[WARN] {len(broken_links)} unresolved wikilinks (pass --strict-links to list all; sample: {broken_links[:5]})")

    hard_errors = len(math_errors) + len(schema_errors) + len(purity_errors) + len(asset_errors) + (len(broken_links) if args.strict_links else 0)
    print(
        f"Checked {len(md_files)} Markdown files ({len(topic_notes)} topic notes, {math_blocks} display equations): "
        f"math_errors={len(math_errors)}, schema_errors={len(schema_errors)}, "
        f"purity_errors={len(purity_errors)}, asset_errors={len(asset_errors)}, unresolved_links={len(broken_links)}."
    )
    return 1 if hard_errors else 0


# ---------------------------------------------------------------------------
# Subcommands: Bidirectional LAN PDF Sync (pdf-status / pdf-serve / pdf-sync)
# ---------------------------------------------------------------------------

def is_safe_paper_relpath(relpath: str) -> bool:
    norm = relpath.replace("\\", "/").lstrip("/")
    if ".." in norm.split("/") or not norm.lower().endswith(".pdf"):
        return False
    parts = norm.split("/")
    return len(parts) >= 2 and parts[0] in PAPER_SUBDIRS


def scan_local_papers(papers_dir: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    if not papers_dir.exists():
        return found
    for sub in PAPER_SUBDIRS:
        sdir = papers_dir / sub
        if not sdir.exists():
            continue
        for pdf in sorted(sdir.rglob("*.pdf")):
            rel = pdf.relative_to(papers_dir).as_posix()
            found[rel] = {
                "relpath": rel,
                "sha256": sha256_file(pdf),
                "size": pdf.stat().st_size,
            }
    return found


def cmd_pdf_status(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    papers_dir = Path(args.papers_dir or cfg["papers_dir"])
    manifest_entries: dict[str, dict[str, Any]] = {}
    if PDF_MANIFEST_PATH.exists():
        for ln in PDF_MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                manifest_entries[obj["relpath"]] = obj

    present = []
    missing = []
    for rel, obj in sorted(manifest_entries.items()):
        if (papers_dir / rel).exists():
            present.append(rel)
        else:
            missing.append(rel)

    untracked_local = []
    if papers_dir.exists():
        for sub in PAPER_SUBDIRS:
            sdir = papers_dir / sub
            if sdir.exists():
                for pdf in sorted(sdir.rglob("*.pdf")):
                    rel = pdf.relative_to(papers_dir).as_posix()
                    if rel not in manifest_entries:
                        untracked_local.append(rel)

    peer = resolve_peer(None, cfg)
    print(f"Papers directory: {papers_dir} | Default LAN peer: {peer}")
    print(f"Manifest PDFs: {len(manifest_entries)} | Local present: {len(present)} | Local missing: {len(missing)} | Local unindexed: {len(untracked_local)}")
    if missing:
        print("Sample missing locally (run `python tools/lit.py pdf-sync` when peer is serving):")
        for m in missing[:10]:
            print(f"  - {m}")
    if untracked_local:
        print("Sample unindexed local PDFs (run `python tools/lit.py index` to register):")
        for u in untracked_local[:10]:
            print(f"  + {u}")
    return 0


class PaperSyncHandler(http.server.BaseHTTPRequestHandler):
    papers_dir: Path = DEFAULT_PAPERS_DIR

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[pdf-serve] {self.address_string()} - {fmt % args}")

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/manifest":
            items = list(scan_local_papers(self.papers_dir).values())
            self._send_json(200, {"papers": items})
            return
        if parsed.path == "/api/file":
            qs = urllib.parse.parse_qs(parsed.query)
            rel = (qs.get("path") or [""])[0]
            if not is_safe_paper_relpath(rel):
                self._send_json(403, {"error": "Invalid or forbidden relative path"})
                return
            fpath = self.papers_dir / rel
            if not fpath.exists():
                self._send_json(404, {"error": "File not found"})
                return
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._send_json(404, {"error": "Unknown endpoint"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/file":
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        qs = urllib.parse.parse_qs(parsed.query)
        rel = (qs.get("path") or [""])[0]
        expected_sha = (qs.get("sha256") or [""])[0]
        if not is_safe_paper_relpath(rel):
            self._send_json(403, {"error": "Invalid or forbidden relative path"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 300 * 1024 * 1024:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return
        data = self.rfile.read(length)
        actual_sha = hashlib.sha256(data).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            self._send_json(400, {"error": f"SHA256 mismatch: expected {expected_sha}, got {actual_sha}"})
            return
        dst = self.papers_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".pdf.part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        self._send_json(200, {"ok": True, "relpath": rel, "sha256": actual_sha, "size": len(data)})


def cmd_pdf_serve(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    papers_dir = Path(args.papers_dir or cfg["papers_dir"])
    for sub in PAPER_SUBDIRS:
        (papers_dir / sub).mkdir(parents=True, exist_ok=True)
    PaperSyncHandler.papers_dir = papers_dir
    port = int(args.port or cfg.get("port", DEFAULT_PORT))
    server = http.server.ThreadingHTTPServer((args.host, port), PaperSyncHandler)
    local_ips = sorted(ip for ip in get_local_ipv4s() if not ip.startswith("127."))
    print(f"Serving {papers_dir} ({', '.join(PAPER_SUBDIRS)}) on {args.host}:{port} (LAN IPs: {local_ips})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped pdf-serve.")
    finally:
        server.server_close()
    return 0


def cmd_pdf_sync(args: argparse.Namespace) -> int:
    cfg = load_local_config()
    papers_dir = Path(args.papers_dir or cfg["papers_dir"])
    for sub in PAPER_SUBDIRS:
        (papers_dir / sub).mkdir(parents=True, exist_ok=True)

    # Optional SMB / shared folder sync mode
    if args.smb:
        smb_root = Path(args.smb)
        if not smb_root.exists():
            print(f"SMB path not reachable: {smb_root}", file=sys.stderr)
            return 1
        local_map = scan_local_papers(papers_dir)
        remote_map = scan_local_papers(smb_root)
        pulled = pushed = 0
        if not args.push_only:
            for rel in sorted(remote_map):
                if rel not in local_map:
                    dst = papers_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(smb_root / rel, dst)
                    pulled += 1
        if not args.pull_only:
            for rel in sorted(local_map):
                if rel not in remote_map:
                    dst = smb_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(papers_dir / rel, dst)
                    pushed += 1
        if papers_dir.resolve() == Path(cfg["papers_dir"]).resolve():
            build_catalog(papers_dir, write_disk=True)
        print(f"SMB sync complete with {smb_root}: pulled={pulled}, pushed={pushed}")
        return 0

    peer = resolve_peer(args.peer, cfg)
    base_url = peer if peer.startswith("http") else f"http://{peer}"
    try:
        with urllib.request.urlopen(f"{base_url}/api/manifest", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        print(
            f"Cannot reach peer {base_url} ({exc}).\n"
            f"Start `python tools/lit.py pdf-serve` on the peer machine first (or pass --smb \\\\<IP>\\Papers).",
            file=sys.stderr,
        )
        return 1

    remote_map = {item["relpath"]: item for item in payload.get("papers", []) if is_safe_paper_relpath(item.get("relpath", ""))}
    local_map = scan_local_papers(papers_dir)
    pulled = pushed = 0

    if not args.push_only:
        for rel, rinfo in sorted(remote_map.items()):
            if rel not in local_map or (args.force and local_map[rel]["sha256"] != rinfo["sha256"]):
                q = urllib.parse.urlencode({"path": rel})
                with urllib.request.urlopen(f"{base_url}/api/file?{q}", timeout=60) as resp:
                    data = resp.read()
                if rinfo.get("sha256") and hashlib.sha256(data).hexdigest() != rinfo["sha256"]:
                    print(f"[error] SHA256 mismatch pulling {rel}", file=sys.stderr)
                    return 1
                dst = papers_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                pulled += 1
                print(f"  <- Pulled {rel} ({len(data):,} bytes)")

    if not args.pull_only:
        for rel, linfo in sorted(local_map.items()):
            if rel not in remote_map or (args.force and remote_map[rel]["sha256"] != linfo["sha256"]):
                data = (papers_dir / rel).read_bytes()
                q = urllib.parse.urlencode({"path": rel, "sha256": linfo["sha256"]})
                req = urllib.request.Request(
                    f"{base_url}/api/file?{q}",
                    data=data,
                    method="POST",
                    headers={"Content-Type": "application/pdf", "Content-Length": str(len(data))},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    _ = resp.read()
                pushed += 1
                print(f"  -> Pushed {rel} ({len(data):,} bytes)")

    if papers_dir.resolve() == Path(cfg["papers_dir"]).resolve():
        build_catalog(papers_dir, write_disk=True)
    print(f"LAN sync complete with {base_url}: pulled={pulled}, pushed={pushed}.")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build Literature/catalog.jsonl and Literature/pdf-manifest.jsonl")
    p_idx.add_argument("--papers-dir", help="Override local Papers root (default D:/3D/Projects/Papers)")
    p_idx.set_defaults(func=cmd_index)

    p_s = sub.add_parser("search", help="Search notes and Q&A cards")
    p_s.add_argument("query", help="Keywords (Chinese or English, e.g. '3D IBL 蒸腾' or 'panel stall')")
    p_s.add_argument("--topic", help="Filter topic prefix (01, 02, 03, 04)")
    p_s.add_argument("--status", help="Filter status (read, curated, abstract-reviewed)")
    p_s.add_argument("--top", type=int, default=8, help="Max results (default 8)")
    p_s.add_argument("--fulltext", action="store_true", help="Also scan full note bodies and return matching line snippets")
    p_s.add_argument("--json", action="store_true", help="Output structured JSON")
    p_s.set_defaults(func=cmd_search)

    p_r = sub.add_parser("read", help="Read note digest/TOC or slice specific sections")
    p_r.add_argument("target", help="Note id, filename stem, or title substring")
    p_r.add_argument(
        "--sec",
        help="Comma-separated section slots or keywords (problem,method,errata,experiments,contributions,limits,links,all)",
    )
    p_r.add_argument("--lines", help="Exact line range START-END (e.g. 45-120)")
    p_r.set_defaults(func=cmd_read)

    p_ask = sub.add_parser("ask", help="Create a project-agnostic research question card")
    p_ask.add_argument("--title", required=True, help="Self-contained scientific/algorithmic question title")
    p_ask.add_argument("--topic", default="04", help="Target topic (01, 02, 03, 04)")
    p_ask.add_argument("--priority", choices=("P0", "P1", "P2"), default="P1", help="Priority (P0=blocking)")
    p_ask.add_argument("--slug", help="Optional short ASCII slug for filename")
    p_ask.add_argument("--checked", help="Comma-separated note IDs/titles already checked")
    p_ask.add_argument("--body", help="Detailed constraints, equations, and desired evidence")
    p_ask.add_argument("--body-file", help="Read question body from UTF-8 file")
    p_ask.set_defaults(func=cmd_ask)

    p_qs = sub.add_parser("questions", help="List open/answered research questions")
    p_qs.add_argument("--status", choices=("open", "answered", "closed", "all"), default="open")
    p_qs.add_argument("--topic", help="Filter topic (01, 02, 03, 04)")
    p_qs.add_argument("--json", action="store_true", help="Output JSON")
    p_qs.set_defaults(func=cmd_questions)

    p_ans = sub.add_parser("answer", help="Record literature findings into a question card")
    p_ans.add_argument("qid", help="Question ID (e.g. Q-20261224-xxx)")
    p_ans.add_argument("--notes", help="Comma-separated note stems added/linked to answer this question")
    p_ans.add_argument("--summary", help="Synthesized answer Markdown text")
    p_ans.add_argument("--summary-file", help="Read synthesized answer Markdown from UTF-8 file")
    p_ans.add_argument("--status", choices=("answered", "open", "closed"), default="answered")
    p_ans.set_defaults(func=cmd_answer)

    p_chk = sub.add_parser("check", help="Run math, YAML schema, purity, and asset checks")
    p_chk.add_argument("--strict-links", action="store_true", help="Fail on unresolved wikilinks")
    p_chk.set_defaults(func=cmd_check)

    p_ps = sub.add_parser("pdf-status", help="Show local vs manifest PDF availability")
    p_ps.add_argument("--papers-dir", help="Override local Papers root")
    p_ps.set_defaults(func=cmd_pdf_status)

    p_srv = sub.add_parser("pdf-serve", help="Serve local Papers/01..04 over LAN HTTP for peer sync")
    p_srv.add_argument("--host", default="0.0.0.0", help="Bind address (default 0.0.0.0)")
    p_srv.add_argument("--port", type=int, help=f"Bind port (default {DEFAULT_PORT})")
    p_srv.add_argument("--papers-dir", help="Override local Papers root")
    p_srv.set_defaults(func=cmd_pdf_serve)

    p_syn = sub.add_parser("pdf-sync", help="Bidirectionally sync missing PDFs with LAN peer")
    p_syn.add_argument("--peer", help="Peer host:port (auto-detects 192.168.3.58 <-> 192.168.3.9)")
    p_syn.add_argument("--smb", help="Optional SMB/UNC directory path (e.g. \\\\192.168.3.58\\Papers)")
    p_syn.add_argument("--papers-dir", help="Override local Papers root")
    p_syn.add_argument("--pull-only", action="store_true", help="Only pull missing PDFs from peer")
    p_syn.add_argument("--push-only", action="store_true", help="Only push local PDFs missing on peer")
    p_syn.add_argument("--force", action="store_true", help="Overwrite if SHA256 differs")
    p_syn.set_defaults(func=cmd_pdf_sync)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
