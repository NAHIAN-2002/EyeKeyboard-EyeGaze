"""Quick phrases: spoken instantly from the PHRASES panel. User/caregiver editable (data/phrases.json)."""
import json
from pathlib import Path

DEFAULT_PHRASES = [
    "Yes", "No", "Thank you", "Please", "Help me", "I'm in pain",
    "I need water", "I need the toilet", "I'm hungry", "I'm tired", "Call the nurse", "Call my family",
    "Please adjust my position", "I'm cold", "I'm hot", "Please wait",
]


class PhraseBook:
    def __init__(self, phrases=None):
        self.phrases = list(DEFAULT_PHRASES if phrases is None else phrases)

    def __len__(self):
        return len(self.phrases)

    def __getitem__(self, i):
        return self.phrases[i]

    def add(self, phrase):
        phrase = phrase.strip()
        if phrase and phrase not in self.phrases:
            self.phrases.append(phrase)

    def remove(self, phrase):
        if phrase in self.phrases:
            self.phrases.remove(phrase)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"phrases": self.phrases}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Load from JSON; fall back to defaults if the file is missing or damaged."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            phrases = [p for p in data["phrases"] if isinstance(p, str) and p.strip()]
            return cls(phrases) if phrases else cls()
        except (OSError, ValueError, KeyError, TypeError):
            return cls()
