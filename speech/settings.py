import json
from dataclasses import asdict, dataclass
from pathlib import Path

RATE_MIN, RATE_MAX, RATE_STEP = 80, 300, 15


@dataclass
class SpeechSettings:
    voice_id: str = ""        # '' = system default voice
    rate_wpm: int = 170

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        try:
            d = json.loads(Path(path).read_text())
            rate = int(d.get("rate_wpm", 170))
            return cls(str(d.get("voice_id", "")), min(max(rate, RATE_MIN), RATE_MAX))
        except (OSError, ValueError, TypeError, AttributeError):
            return cls()
