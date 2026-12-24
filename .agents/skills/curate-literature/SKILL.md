---
name: curate-literature
description: Manage Literature-Vault on either workstation (192.168.3.9 or 192.168.3.58): triage and answer open research questions from Literature/Questions/, download and archive PDFs, write objective Obsidian paper notes, sync PDFs over LAN, and run vault quality checks.
---

# Curate Literature Vault (For Literature Research & Management Agents)

Use this skill when working on `Literature-Vault` (supported identically on both `192.168.3.9` and `192.168.3.58`) to answer technical questions filed by development agents, ingest new papers, maintain topic maps, or synchronize PDFs across the two LAN machines.

Always read `docs/summerize.md`, `docs/obsidian-math.md`, and `docs/pdf-figure-extraction.md` before authoring or editing paper notes.

## 1. Work Prioritization Queue

When asked to curate, research, or update the literature vault without a specific single paper assigned, process work in this exact order:

1. **Priority 1 — Open Developer Questions (`P0` → `P1` → `P2`)**:
   ```powershell
   python tools/lit.py questions --status open
   ```
   Read each open `Literature/Questions/Q-*.md` card to understand the exact mathematical/physical/algorithmic gap and already-checked notes.
2. **Priority 2 — Curated Backlog (`Literature/待读论文清单.md`)**:
   Pick `P0` / `P1` items or locally archived unindexed PDFs (`python tools/lit.py pdf-status`).

## 2. End-to-End Paper Research & Ingestion Workflow

1. **Targeted Literature Discovery & PDF Acquisition**:
   - Search primary sources (arXiv, DOI/publisher pages, AIAA ARC, JCP, JFM, ICML/NeurIPS/ICLR).
   - For AIAA ARC / *Journal of Aircraft* / *AIAA Journal* DOIs on campus direct connection (bypassing proxy), use `journal-downloader`:
     ```powershell
     node journal-downloader/download.js <DOI>
     ```
   - Move verified full-text PDFs into `D:\3D\Projects\Papers\<四大主题>\` (`01-传统飞行器设计`, `02-生成式设计`, `03-神经网络`, `04-势流与可微伴随`) using clean `FirstAuthorYear_ShortKeyword.pdf` naming. Never fabricate local PDF paths if full text was not downloaded.
2. **Write High-Density Objective Note (`Literature/<四大主题>/<Title>.md`)**:
   - Follow `docs/summerize.md` and `docs/obsidian-math.md` strictly:
     - **100% Project-Agnostic**: NEVER mention personal projects (`DPanel`, `GRASS-plane`, `freeAss`, `机翼生成器`, `本项目`) inside any single-paper note or question card.
     - Include complete YAML frontmatter (`title`, `authors`, `year`, `venue`, `doi`/`arxiv`, `url`, `code`, `source`, `status: read`, `tags`).
     - Include `> [!abstract]` translation followed immediately by `# 一句话定位` (1–2 bolded sentences stating problem/input → core operator/equation → quantitative result → hard validity boundary).
     - State concrete equations (`$$` on standalone lines + `**通俗解释：**`), tensor/variable dimensions, numerical stabilization tricks, errata/typos in the original paper, benchmark envelopes, and negative ablations.
     - Export essential architecture/method figures via `tools/extract-pdf-figure.ps1` into `Literature/assets/<slug>/` with original paper figure numbering (`论文中图x`).
3. **Link into Topic Map & Close Question Card**:
   - Add the new note into its corresponding `Literature/Topics/*.md` table/lineage (distinguishing direct inheritance, mathematical duality, method comparison, or complementary module), and remove it from `Literature/待读论文清单.md` if listed there.
   - If resolving a `Q-*` question card, synthesize a direct, equation-backed answer comparing candidate methods and implementation trade-offs:
     ```powershell
     python tools/lit.py answer <Q-ID> --notes "<New Note Stem 1>,<Note Stem 2>" --summary-file <answer.md>
     ```

## 3. Mandatory Quality Gate & Index Rebuild

Before finishing or committing any vault changes, ALWAYS run both commands and fix every reported error:

```powershell
python tools/lit.py index
python tools/lit.py check
```
`lit.py check` validates Obsidian math delimiters, required YAML fields, `# 一句话定位` presence, zero project-name leakage, and embedded image assets.

## 4. Dual-Machine Git & LAN PDF Sync (`192.168.3.9` ↔ `192.168.3.58`)

PDF originals in `D:\3D\Projects\Papers` are excluded from Git and tracked via `Literature/pdf-manifest.jsonl` (which only indexes `01-传统飞行器设计`, `02-生成式设计`, `03-神经网络`, `04-势流与可微伴随`, and `_inbox`, ignoring unrelated folders).

- Check local PDF sync status anytime:
  ```powershell
  python tools/lit.py pdf-status
  ```
- Bidirectionally sync missing PDFs across LAN (`lit.py` auto-detects `192.168.3.58:8765` when run on `.9` and `192.168.3.9:8765` when run on `.58`):
  1. On either machine (the server side), run:
     ```powershell
     python tools/lit.py pdf-serve
     ```
  2. On the other machine, run one command to pull missing PDFs, push new local PDFs, verify SHA256 hashes, and refresh `pdf-manifest.jsonl`:
     ```powershell
     python tools/lit.py pdf-sync
     ```
  *(Alternatively, if Windows SMB file sharing is mounted, run `python tools/lit.py pdf-sync --smb \\192.168.3.58\Papers` without starting `pdf-serve`.)*
