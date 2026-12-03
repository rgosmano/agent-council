from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    raw: dict
    path: Path

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or ROOT / "config.toml"
        return cls(tomllib.loads(path.read_text(encoding="utf-8")), path)

    def __getitem__(self, key: str) -> dict:
        return self.raw[key]

    def ts(self, section: str, key: str) -> int:
        return int(datetime.fromisoformat(self.raw[section][key]).replace(tzinfo=timezone.utc).timestamp())

    def design_hash(self) -> str:
        """Hash of everything that defines the strategy: config, prompts, decision code."""
        h = hashlib.sha256()
        h.update(self.path.read_bytes())
        for name in ("prompts.py", "seats.py", "aggregate.py", "risk.py", "council.py"):
            h.update((ROOT / "council" / name).read_bytes())
        return h.hexdigest()[:16]


DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache"
REPORT_DIR = ROOT / "reports"
