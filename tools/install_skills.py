#!/usr/bin/env python3
"""Install Literature-Vault skills into the user's global ~/.agents/skills/ directory.

Run once on each machine (192.168.3.9 and 192.168.3.58) after `git pull`:
    python tools/install_skills.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_SKILLS = ROOT / ".agents" / "skills"
DST_SKILLS = Path.home() / ".agents" / "skills"


def main() -> int:
    DST_SKILLS.mkdir(parents=True, exist_ok=True)
    vault_posix = ROOT.as_posix()
    installed = []
    for skill_dir in sorted(SRC_SKILLS.iterdir()):
        skill_md = skill_dir / "SKILL.md"
        if not skill_dir.is_dir() or not skill_md.exists():
            continue
        target_dir = DST_SKILLS / skill_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        # Replace default d:/3D/Projects/vault path with actual local repo path on this machine
        text = skill_md.read_text(encoding="utf-8")
        text = text.replace("d:/3D/Projects/vault", vault_posix)
        (target_dir / "SKILL.md").write_text(text, encoding="utf-8")
        (target_dir / ".vault_root").write_text(vault_posix + "\n", encoding="utf-8")
        installed.append(f"{skill_dir.name} -> {target_dir}")

    print(f"Installed {len(installed)} skills (vault root = {vault_posix}):")
    for item in installed:
        print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
