"""Copy-typing study: the participant types shown phrases; we measure speed and error rate.

Start with `python keyboard_app.py --study 10` (optionally `--study-file my_phrases.txt`). The target
appears above the typed text; SPEAK submits the phrase (nothing is spoken in study mode).
"""
import random
from pathlib import Path

from .metrics import error_rate, msd, wpm

STUDY_PHRASES = [
    "I need some water.", "Please turn on the light.", "Can you call my daughter?", "I am feeling tired today.",
    "Thank you for helping me.", "I would like some tea.", "Please close the window.",
    "I want to watch television.", "Can you adjust my pillow?", "I need to use the bathroom.",
    "It is too cold in here.", "Please open the door.", "I would like to go outside.",
    "What time is it?", "I am hungry.", "Could you read me the news?", "Please bring my glasses.",
    "I feel much better now.", "Can I have a blanket?", "Good morning, how are you?",
    "I would like to rest now.", "Please turn up the volume.", "Where is my phone?",
    "I love you very much.", "Can you help me sit up?",
]


def load_phrases(path):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    phrases = [l.strip() for l in lines if l.strip()]
    if not phrases:
        raise ValueError("The phrase file is empty")
    return phrases


class StudySession:
    def __init__(self, phrases=None, count=10, shuffle=True, seed=None):
        pool = list(phrases or STUDY_PHRASES)
        if shuffle:
            random.Random(seed).shuffle(pool)
        self.phrases = pool[: max(1, min(count, len(pool)))]
        self.index = 0
        self.results = []
        self._first_key = None

    @property
    def finished(self):
        return self.index >= len(self.phrases)

    @property
    def done(self):
        return self.index

    @property
    def current(self):
        return None if self.finished else self.phrases[self.index]

    def banner(self):
        if self.finished:
            return "Study complete - thank you!"
        return f"Type ({self.index + 1}/{len(self.phrases)}): {self.current}"

    def start(self, now):
        self._first_key = None

    def note_key(self, now):
        """Time is measured from the first key press of each phrase."""
        if self._first_key is None:
            self._first_key = now

    def submit(self, typed, now, keystrokes):
        """Score the typed text against the current target and move on."""
        target = self.current
        if target is None:
            raise RuntimeError("study already finished")
        typed = typed.strip()
        secs = max(now - self._first_key, 0.0) if self._first_key is not None else 0.0
        r = {"index": self.index, "chars": len(target), "typed_chars": len(typed), "msd": msd(target, typed),
             "denominator": max(len(target), len(typed), 1), "error_rate": round(error_rate(target, typed), 4),
             "seconds": round(secs, 3), "wpm": None if wpm(len(typed), secs) is None else round(wpm(len(typed), secs), 2),
             "ks": keystrokes, "target": target, "typed": typed}
        self.results.append(r)
        self.index += 1
        self._first_key = None
        return r
