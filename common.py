"""Small types shared by several modules."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Voice:
    id: str                 # 'sys:<driver id>' or 'clone:<profile id>'
    name: str
    kind: str = "system"    # 'system' | 'cloned'
    language: str = ""

    @property
    def short_name(self):
        """Compact label that fits on a key."""
        if self.kind == "cloned":
            return f"{self.name} (my voice)"
        n = re.sub(r"^Microsoft\s+", "", self.name)
        n = re.sub(r"\s+Desktop\b", "", n)
        n = re.sub(r"\s+-\s+.*$", "", n)
        return n.strip() or self.name


class Suggestion(str):
    """A suggestion shown in a slot. Behaves like its text, plus how to apply it.

    kind          'word' (complete / next word) or 'sentence' (a whole remembered sentence)
    replace_from  index in the typed text where the suggestion starts replacing it
                  (None = unknown; the keyboard derives it from the word being typed)
    """
    kind: str
    replace_from: object

    def __new__(cls, text, kind="word", replace_from=None):
        obj = super().__new__(cls, text)
        obj.kind = kind
        obj.replace_from = replace_from
        return obj

    @property
    def label(self):
        """Text for the key: long sentences are shortened (the full sentence is still inserted)."""
        return self if len(self) <= 26 else self[:24].rstrip() + "..."
