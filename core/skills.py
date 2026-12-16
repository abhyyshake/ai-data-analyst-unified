# core/skills.py
"""Progressive-Disclosure Agent Skills Registry.

Discovers Markdown skill packages under `skills/<skill-name>/SKILL.md` dynamically at runtime.
  - Tier 1 (Startup / Base Prompt): Injects ONLY `name` + 1-line `description` (~15-25 tokens/skill).
  - Tier 2 (On-Demand Activation): Agent calls `load_skill([names])` to pull ONLY the relevant
    Principal-level playbooks into context for the current task & discovered data.

Add any new domain (e.g. `skills/domain-healthcare/SKILL.md`) with ZERO Python code changes!
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

SKILLS_ROOT = Path(__file__).resolve().parent.parent / "skills"


@dataclass(frozen=True)
class SkillMeta:
    name: str
    category: str
    description: str
    path: Path


def _parse_frontmatter(raw: str) -> tuple[Dict[str, str], str]:
    """Parse lightweight YAML frontmatter delimited by `---` lines."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    if not m:
        return {}, raw.strip()
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, m.group(2).strip()


def discover_skills(skills_dir: Optional[Path] = None) -> Dict[str, SkillMeta]:
    """Scan both core (`skills/*/SKILL.md`) and self-learned (`skills/learned/*/SKILL.md`) skills."""
    root = Path(skills_dir) if skills_dir else SKILLS_ROOT
    found: Dict[str, SkillMeta] = {}
    if not root.exists():
        return found

    candidates = sorted(root.glob("*/SKILL.md")) + sorted((root / "learned").glob("*/SKILL.md"))
    for skill_md in candidates:
        try:
            raw = skill_md.read_text(encoding="utf-8")
            fm, _ = _parse_frontmatter(raw)
            name = fm.get("name") or skill_md.parent.name
            is_learned = skill_md.parent.parent.name == "learned"
            category = fm.get("category") or ("learned" if is_learned else "general")
            desc = fm.get("description") or f"Best practices for {name}."
            found[name] = SkillMeta(name=name, category=category, description=desc, path=skill_md)
        except Exception:
            continue
    return found


def save_learned_skill(
    name: str,
    description: str,
    body: str,
    category: str = "learned",
    skills_dir: Optional[Path] = None,
) -> Path:
    """Persist a newly synthesized, verified skill under `skills/learned/<slug>/SKILL.md`."""
    root = Path(skills_dir) if skills_dir else SKILLS_ROOT
    slug = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")[:50] or "custom-skill"
    target_dir = root / "learned" / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    desc_clean = description.replace("\n", " ").strip()[:160]
    cat_clean = re.sub(r"[^a-z0-9_-]+", "", category.strip().lower()) or "learned"
    content = (
        f"---\n"
        f"name: {slug}\n"
        f"category: {cat_clean}\n"
        f"description: {desc_clean}\n"
        f"---\n"
        f"{body.strip()}\n"
    )
    skill_path = target_dir / "SKILL.md"
    skill_path.write_text(content, encoding="utf-8")
    return skill_path


def delete_learned_skill(name: str, skills_dir: Optional[Path] = None) -> bool:
    """Allow users to remove a self-learned skill safely (never deletes built-in skills)."""
    root = Path(skills_dir) if skills_dir else SKILLS_ROOT
    slug = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")
    target_dir = (root / "learned" / slug).resolve()
    learned_root = (root / "learned").resolve()
    if target_dir.exists() and target_dir.parent == learned_root:
        import shutil

        shutil.rmtree(target_dir)
        return True
    return False


def render_skill_catalog(skills_dir: Optional[Path] = None) -> str:
    """Tier-1 ultra-compact skill index injected into the agent prompt (~15-20 tokens/skill)."""
    skills = discover_skills(skills_dir)
    if not skills:
        return "  (no skills installed)"
    lines = []
    for s in skills.values():
        short_desc = s.description if len(s.description) <= 115 else s.description[:112] + "..."
        lines.append(f"  - `{s.name}` [{s.category}]: {short_desc}")
    return "\n".join(lines)


def load_skill_body(name: str, skills_dir: Optional[Path] = None) -> Optional[str]:
    """Tier-2 on-demand loader returning the Markdown instruction body for a named skill."""
    skills = discover_skills(skills_dir)
    target = skills.get(name)
    if not target:
        # Case-insensitive / fuzzy fallback on folder or slug
        lower = name.strip().lower()
        for k, v in skills.items():
            if k.lower() == lower or v.path.parent.name.lower() == lower:
                target = v
                break
    if not target:
        return None
    _, body = _parse_frontmatter(target.path.read_text(encoding="utf-8"))
    return body


def list_skills_metadata(skills_dir: Optional[Path] = None) -> List[Dict[str, str]]:
    """JSON-serializable list of available skills for API/UI discovery."""
    return [
        {"name": s.name, "category": s.category, "description": s.description}
        for s in discover_skills(skills_dir).values()
    ]
