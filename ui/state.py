"""Typed text + keyboard mode, independent of any drawing or gaze code."""
import re

from common import Suggestion

SENTENCE_END = ".?!"
SPACED_PUNCT = (". ", ", ", "? ", "! ")


class KeyboardState:
    MAX_HISTORY = 100

    def __init__(self, suggester, ui_cfg):
        self.suggester, self.ui = suggester, ui_cfg
        self.text = ""
        self.mode = "letters"          # letters | symbols | phrases | rest | alert
        self.page = 0
        self.suggestions = []
        self.spoken = []               # sentences spoken so far (newest last)
        self.dwell_scale = 1.0         # >1 = slower, <1 = faster
        self.banner = ""               # optional line above the typed text (study mode shows the target)
        self.history = []
        self.version = 0
        self.refresh()

    # ---------- internals ----------
    def _bump(self):
        self.version += 1

    def refresh(self):
        raw = list(self.suggester.suggest(self.text, self.ui.suggestions))[: self.ui.suggestions]
        self.suggestions = [self._coerce(x) for x in raw]

    def _coerce(self, x):
        """Plain strings (simple suggesters) -> Suggestion with a sensible replace position."""
        if isinstance(x, Suggestion) and x.replace_from is not None:
            return x
        partial = self.partial_word()
        if partial and str(x).lower().startswith(partial.lower()):
            return Suggestion(str(x), getattr(x, "kind", "word"), len(self.text) - len(partial))
        return Suggestion(str(x), getattr(x, "kind", "word"), len(self.text))

    def _edit(self, new_text):
        if new_text == self.text:
            return
        self.history.append(self.text)
        del self.history[: -self.MAX_HISTORY]
        self.text = new_text
        self.refresh()
        self._bump()

    @staticmethod
    def _starts_sentence(text):
        if text.strip() == "" or text.endswith("\n"):
            return True
        return text.endswith(" ") and text.rstrip(" ")[-1] in SENTENCE_END

    def partial_word(self):
        m = re.search(r"[A-Za-z']+$", self.text)
        return m.group(0) if m else ""

    # ---------- editing ----------
    @staticmethod
    def _fix_pronoun(text):
        """A finished lone 'i' (or i'm, i'll, i'd, i've) becomes 'I'."""
        return re.sub(r"(?<![A-Za-z'])i((?:'(?:m|ll|d|ve))?)$", r"I\1", text)

    def type_char(self, ch):
        if ch in ".,?!":
            base = self._fix_pronoun(self.text.rstrip(" "))
            if base:                                   # never start with punctuation
                self._edit(base + ch + " ")
        elif ch.isalpha():
            self._edit(self.text + (ch.upper() if self._starts_sentence(self.text) else ch))
        else:
            self._edit(self.text + ch)

    def space(self):
        if self.text and not self.text.endswith(" "):
            self._edit(self._fix_pronoun(self.text) + " ")

    def backspace(self):
        if self.text.endswith(SPACED_PUNCT):
            self._edit(self.text[:-2])
        else:
            self._edit(self.text[:-1])

    def delete_word(self):
        s = self.text.rstrip(" ")
        self._edit(s[: s.rfind(" ") + 1] if " " in s else "")

    def clear(self):
        self._edit("")

    def reset_text(self, banner=None):
        """Empty the line without an undo step (used between study phrases)."""
        self.text, self.history = "", []
        if banner is not None:
            self.banner = banner
        self.refresh()
        self._bump()

    def undo(self):
        if self.history:
            self.text = self.history.pop()
            self.refresh()
            self._bump()

    def _accept_text(self, i):
        """Text that would result from picking suggestion i (None if there is none)."""
        if not 0 <= i < len(self.suggestions):
            return None
        sg = self.suggestions[i]
        rf = min(max(sg.replace_from, 0), len(self.text))
        base = self.text[:rf]
        if base and not base.endswith((" ", "\n")) and rf == len(self.text):
            base += " "                                       # appending a new word needs a space
        s = str(sg)
        if sg.kind == "word" and self._starts_sentence(base) and s[:1].isalpha():
            s = s[0].upper() + s[1:]
        return base + s + " "

    def accept_suggestion(self, i):
        new = self._accept_text(i)
        if new is not None:
            self._edit(new)

    # ---------- modes ----------
    def set_mode(self, mode):
        if mode != self.mode:
            self.mode, self.page = mode, 0
            self._bump()

    def set_page(self, page, n_pages):
        page = min(max(page, 0), max(n_pages - 1, 0))
        if page != self.page:
            self.page = page
            self._bump()
