"""Cloned-voice profiles: reference clips + consent record, stored locally under data/voices/<id>/."""
import json
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from config import DATA_DIR
from .audio import prepare_reference_audio

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
LANG_RE = re.compile(r"^[a-z]{2,3}(-[a-z]{2,4})?$")


@dataclass
class VoiceProfile:
    id: str
    name: str
    language: str
    created: str
    consent: dict
    ref_files: list
    ref_seconds: float


class VoiceStore:
    def __init__(self, root=None):
        self.root = Path(root or DATA_DIR / "voices")

    @staticmethod
    def slugify(name):
        return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "voice"

    def _unique_id(self, name):
        base, vid, n = self.slugify(name), None, 1
        vid = base
        while (self.root / vid).exists():
            n += 1
            vid = f"{base[:36]}-{n}"
        return vid

    def create(self, name, source_paths, language="en", consent_confirmed=False, consent_note=""):
        """Clone-prepare a voice. Refuses unless the voice owner's consent is confirmed."""
        if not consent_confirmed:
            raise PermissionError("Voice cloning requires confirmation that this is your own voice, "
                                  "or that the voice owner has given permission.")
        name = name.strip()
        if not name:
            raise ValueError("Give the voice a name")
        if not source_paths:
            raise ValueError("Provide at least one recording")
        if not LANG_RE.match(language):
            raise ValueError(f"Invalid language code '{language}' (e.g. en, es, fr)")
        self.root.mkdir(parents=True, exist_ok=True)
        vid = self._unique_id(name)
        tmp = self.root / f".tmp-{uuid.uuid4().hex[:8]}"
        tmp.mkdir()
        try:
            files, secs = prepare_reference_audio(source_paths, tmp)
            profile = VoiceProfile(vid, name, language, time.strftime("%Y-%m-%d %H:%M:%S"),
                                   {"confirmed": True, "note": consent_note}, files, round(secs, 1))
            (tmp / "profile.json").write_text(json.dumps(asdict(profile), indent=2, ensure_ascii=False),
                                              encoding="utf-8")
            tmp.rename(self.root / vid)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return profile

    def get(self, vid):
        if not ID_RE.match(vid or ""):
            return None
        try:
            d = json.loads((self.root / vid / "profile.json").read_text(encoding="utf-8"))
            return VoiceProfile(**d)
        except (OSError, ValueError, TypeError):
            return None

    def list(self):
        if not self.root.exists():
            return []
        out = [self.get(p.name) for p in sorted(self.root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
        return sorted((p for p in out if p), key=lambda p: p.created)

    def ref_paths(self, profile):
        return [self.root / profile.id / f for f in profile.ref_files]

    def cache_dir(self, vid):
        d = self.root / vid / "cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def delete(self, vid):
        if not ID_RE.match(vid or "") or not (self.root / vid).is_dir():
            return False
        shutil.rmtree(self.root / vid)
        return True
