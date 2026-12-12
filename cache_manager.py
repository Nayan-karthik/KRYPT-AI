"""In-memory and disk JSON cache for extracted CandidateProfile objects."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from config import CACHE_DIR
from models import CandidateProfile


class ProfileCacheManager:
    """Two-tier (in-memory + disk) cache for Agent 1 CandidateProfile JSONs.

    Keyed by SHA-256 content hash so changing job requirements never forces
    re-extraction of previously parsed resumes.
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir: Path = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: Dict[str, CandidateProfile] = {}

    def _profile_path(self, content_hash: str) -> Path:
        return self.cache_dir / f"{content_hash}.json"

    def get(self, content_hash: str) -> Optional[CandidateProfile]:
        """Return cached CandidateProfile from memory or disk, or None on miss."""
        if content_hash in self._memory:
            return self._memory[content_hash]

        path = self._profile_path(content_hash)
        if not path.exists():
            return None

        try:
            profile = CandidateProfile.model_validate_json(path.read_text(encoding="utf-8"))
            self._memory[content_hash] = profile
            return profile
        except Exception:
            # Corrupted cache file: treat as cache miss and let caller overwrite
            return None

    def set(self, profile: CandidateProfile) -> None:
        """Persist a CandidateProfile to both memory and disk cache."""
        if not profile.content_hash:
            return
        self._memory[profile.content_hash] = profile
        path = self._profile_path(profile.content_hash)
        path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    def count_disk_entries(self) -> int:
        """Return number of cached profile JSON files on disk."""
        if not self.cache_dir.exists():
            return 0
        return sum(1 for _ in self.cache_dir.glob("*.json"))

    def clear(self) -> int:
        """Clear memory and disk profile caches. Returns number of files deleted."""
        self._memory.clear()
        deleted = 0
        if self.cache_dir.exists():
            for path in self.cache_dir.glob("*.json"):
                path.unlink(missing_ok=True)
                deleted += 1
        return deleted
