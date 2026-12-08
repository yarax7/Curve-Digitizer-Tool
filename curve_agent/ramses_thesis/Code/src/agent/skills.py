"""Skills: one folder per pipeline step in Code/skills/, each with a SKILL.md (YAML front matter +
instructions), the open Agent Skills format.

    load_skills() -> {name: Skill}
"""
import os
from dataclasses import dataclass, field

import yaml

from src.common import paths

SKILLS_DIR = os.path.join(paths.ROOT, "skills")


@dataclass
class Skill:
    name: str
    description: str
    step: str
    tools: list
    optional: bool
    body: str
    path: str
    metadata: dict = field(default_factory=dict)

    def brief(self):
        return f"{self.name}: {self.description}"


def parse_skill(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not text.startswith("---"):
        raise ValueError(f"{path}: no front matter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    for key in ("name", "description"):
        if not meta.get(key):
            raise ValueError(f"{path}: front matter needs '{key}'")
    md = {str(k): str(v) for k, v in (meta.get("metadata") or {}).items()}
    folder = os.path.basename(os.path.dirname(path))
    if meta["name"] != folder:
        raise ValueError(f"{path}: name '{meta['name']}' must match its folder '{folder}'")
    return Skill(name=meta["name"], description=" ".join(str(meta["description"]).split()), step=md.get("step", ""),
                 tools=[t.strip() for t in md.get("tools", "").split(",") if t.strip()],
                 optional=md.get("optional", "true").lower() == "true", body=body.strip(), path=path, metadata=md)


def load_skills(folder=SKILLS_DIR):
    out = {}
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name, "SKILL.md")
        if os.path.exists(p):
            s = parse_skill(p)
            out[s.name] = s
    return dict(sorted(out.items(), key=lambda kv: kv[1].step))
