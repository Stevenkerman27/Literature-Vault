---
name: consult-literature
description: Query the local Literature-Vault for aerodynamic/panel methods, generative design, neural operators, and agent harness research, or submit a structured research question when hitting a scientific/algorithmic gap during project development.
---

# Consult Literature Vault (For Project Development Agents)

Use this skill whenever you are working in an engineering/research codebase and need to:
- Select or verify mathematical formulations, discretization schemes, closure equations, neural operator architectures, or generative parameterizations;
- Check physical validity regimes, empirical scaling laws, negative ablations, errata, or benchmark setups (e.g., panel/VLM/IBL/stall models, 3D/CAD/DAG generation, SSM/Transformer/Neural Operators);
- File a targeted literature research request when existing vault notes do not answer a technical question (or only cover an abstract).

## 1. Locate `lit.py`

Run commands against `tools/lit.py` inside the `Literature-Vault` repository (default path `d:/3D/Projects/vault/tools/lit.py`; if installed via `install_skills.py`, check `.vault_root` in this skill folder).

## 2. Two-Step Low-Token Lookup Protocol (Preserve Prefix Cache!)

**NEVER** blindly read 300–600 line Markdown notes from top to bottom or grep raw files over 10 turns. Always follow progressive disclosure in 1–2 turns:

### Step 1 — Search cards & Q&A queue
```powershell
python d:/3D/Projects/vault/tools/lit.py search "<keywords>" [--topic 01|02|03|04] [--fulltext]
```
- Topics: `01` (传统飞行器设计/代理/多保真/RL), `02` (生成式设计/跨布局/3D几何), `03` (神经网络/物理场算子/高效序列/Harness), `04` (势流面元法/IBL/失速/可微伴随).
- Check `status` in the output:
  - `read` / `curated`: Full-text verified; equations and boundaries are reliable.
  - `abstract-reviewed`: Only public abstract verified; **do NOT extrapolate unverified implementation details**—either inspect the local PDF or file a question (`lit.py ask`).
- Also check the `Matching Q&A Cards` block at the bottom of `search` output to see if your question was already answered (`status: answered`) or is already queued (`status: open`).

### Step 2 — Slice ONLY the sections you need
```powershell
# Inspect 30-line digest + section line numbers first (optional):
python d:/3D/Projects/vault/tools/lit.py read <note_id_or_title>

# Slice target sections directly (slots: problem, method, errata, experiments, contributions, limits, links):
python d:/3D/Projects/vault/tools/lit.py read <note_id_or_title> --sec method,limits
```
- For broad architectural comparisons across multiple papers, read the curated roadmap/topic pages first:
  - `Literature/文献关系总览.md`
  - `Literature/Topics/{传统飞行器设计与优化,生成式设计,神经网络与物理场算子,势流面元法与可微伴随}.md`
  - `Literature/04-势流与可微伴随/智能增广势流与面元求解器技术路线综述.md`
- If a multi-paper deep dive requires reading >3 long sections or original PDFs, delegate it to a `research` subagent so raw excerpts stay out of your main coding context.

## 3. Keep Project Decisions Inside Your Project Repo

- **Strict Boundary**: `Literature-Vault` notes and `Questions/` cards must remain **100% project-agnostic** (NEVER write personal project names like `DPanel`, `GRASS-plane`, `freeAss`, or project-specific variable names into `Literature-Vault`).
- Record project-specific architecture decisions, adopted equations, rejected baselines, and linked `Q-YYYYMMDD-*` IDs inside **your current project repository** (e.g., `docs/literature-decisions.md` or module docstrings).

## 4. Filing a Question for the Literature Curation Agent (`lit.py ask`)

When existing vault notes lack a needed derivation, numerical stabilization trick, benchmark geometry detail, or recent paper:

1. Translate your engineering blocker into a **self-contained scientific / mathematical / algorithmic question** (specify governing equations, discretization order, regime such as $Ma/Re/\alpha$, input/output constraints, which vault notes you already checked, and why they are insufficient).
2. Submit the question card:
   ```powershell
   python d:/3D/Projects/vault/tools/lit.py ask `
     --priority P0 `
     --topic 04 `
     --slug "short-ascii-slug" `
     --checked "note-id-1,note-id-2" `
     --title "Self-contained technical question title" `
     --body "1. Context & equations... 2. Bottleneck... 3. Specific formulas/benchmarks needed..."
   ```
   *(Priority: `P0` = blocks current implementation, `P1` = upcoming module design, `P2` = long-term exploration.)*
3. If working across machines (`192.168.3.58` ↔ `192.168.3.9`), commit and `git push` the new `Literature/Questions/Q-*.md` file in `Literature-Vault` so the Literature Agent on either machine can pick it up immediately.
