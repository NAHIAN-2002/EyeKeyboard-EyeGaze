"""PersonalSuggester: word + sentence suggestions that learn from everything the user says.

* Hierarchical n-gram model (trigram -> bigram -> unigram -> base vocabulary), Dirichlet-smoothed, so it
  defers to common English until the user's own habits are clearly established.
* Every count decays with a half-life (recent use matters more) and keeps a time-of-day split
  (morning / afternoon / evening / night), so breakfast words lead in the morning.
* Remembers whole sentences the user speaks and offers them after a few letters (or on an empty line once
  they are used often).
* Everything stays on this computer (one JSON file). Numbers, e-mail addresses, links and other
  password-like text are never learned.
"""
import bisect
import heapq
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from common import Suggestion
from .vocab import STARTERS, PriorVocabulary

SENT_START = "<s>"
TOKEN_RE = re.compile(r"(?<![\w'])[A-Za-z']+(?![\w'])")
SENT_SPLIT = re.compile(r"(?<=[.?!])\s+")
WORD_OK = re.compile(r"^[a-z][a-z']{0,23}$")
UNSAFE = re.compile(r"\d{6,}|@|https?://|www\.|\b(?=\w*\d)(?=\w*[A-Za-z])\w{6,}\b", re.I)   # numbers, mail, links, passwords
FORMAT_VERSION = 1


@dataclass
class ModelParams:
    half_life_days: float = 45.0     # how fast old habits fade
    tod_strength: float = 1.0        # time-of-day influence (0 = off)
    mu1: float = 25.0                # smoothing: larger = trust the lower order for longer
    mu2: float = 4.0
    mu3: float = 1.5
    max_entries: int = 80000
    max_sentences: int = 600
    sentence_slots: int = 2          # at most this many slots show whole sentences
    sentence_min_chars: int = 2      # typed characters before sentences are offered
    sentence_min_uses_empty: float = 2.0   # uses before a sentence shows on an empty line
    accept_bonus: float = 0.5        # extra weight when the user picks a suggestion
    starter_mass: float = 0.02       # prior probability mass for common sentence starters


def bucket_of(ts):
    h = time.localtime(ts).tm_hour
    return 0 if 5 <= h < 11 else 1 if 11 <= h < 17 else 2 if 17 <= h < 22 else 3


def _norm_sentence(s):
    return " ".join(s.split())


class PersonalSuggester:
    def __init__(self, path=None, prior=None, params=None, clock=time.time, learning=True, autosave=True):
        self.path = Path(path) if path else None
        self.prior = prior if prior is not None else PriorVocabulary()
        self.p = params or ModelParams()
        self.clock, self.learning, self.autosave = clock, learning, autosave
        self._lam = math.log(2) / (self.p.half_life_days * 86400.0)
        self._clear()
        self._learn_calls = 0
        if self.path:
            self._load()

    def _clear(self):
        self.uni, self.bi, self.tri, self.sent = {}, {}, {}, {}
        self.blocked = set()
        self._sorted = []
        self._cache = None

    # ================================================================ counters
    def _val(self, e, now, b):
        tot = e[1] + e[2] + e[3] + e[4]
        if tot <= 0:
            return 0.0
        f = math.exp(-self._lam * max(now - e[0], 0.0))
        return tot * f * (1.0 + self.p.tod_strength * (e[1 + b] / tot - 0.25))

    def _add(self, d, key, now, b, amount=1.0):
        e = d.get(key)
        if e is None:
            e = d[key] = [now, 0.0, 0.0, 0.0, 0.0]
            e_new = True
        else:
            f = math.exp(-self._lam * max(now - e[0], 0.0))
            for i in range(1, 5):
                e[i] *= f
            e[0] = now
            e_new = False
        e[1 + b] += amount
        return e_new

    def _uni_info(self, now, b):
        """(total, top personal words) - cached for a minute because it is expensive."""
        c = self._cache
        if c is None or now - c[0] > 60 or c[1] != b:
            vals = [(self._val(e, now, b), w) for w, e in self.uni.items()]
            total = sum(v for v, _ in vals)
            top = [w for _, w in heapq.nlargest(200, vals)]
            c = self._cache = (now, b, total, top)
        return c[2], c[3]

    # ================================================================ learning
    @staticmethod
    def _tokens(unit):
        return [t.strip("'").lower() for t in TOKEN_RE.findall(unit)]

    def learn(self, text, now=None):
        """Learn from a sentence (or several) the user just spoke."""
        if not self.learning or not text:
            return
        now = self.clock() if now is None else now
        b = bucket_of(now)
        for unit in SENT_SPLIT.split(_norm_sentence(text)):
            unit = unit.strip()
            if not unit or len(unit) > 300 or UNSAFE.search(unit):
                continue
            words = [w for w in self._tokens(unit) if WORD_OK.match(w) and w not in self.blocked]
            if not words:
                continue
            seq = [SENT_START] + words
            for i in range(1, len(seq)):
                w, p1 = seq[i], seq[i - 1]
                if self._add(self.uni, w, now, b):
                    bisect.insort(self._sorted, w)
                self._add(self.bi.setdefault(p1, {}), w, now, b)
                if i >= 2:
                    self._add(self.tri.setdefault(f"{seq[i - 2]} {p1}", {}), w, now, b)
            self._remember_sentence(unit, now, b)
        self._cache = None
        self._learn_calls += 1
        if self._learn_calls % 100 == 0:
            self._prune(now)
        if self.autosave and self.path:
            self.save()

    def _remember_sentence(self, unit, now, b, amount=1.0):
        key = unit.lower()
        if any(w in self.blocked for w in self._tokens(unit)):
            return
        rec = self.sent.get(key)
        if rec is None:
            rec = self.sent[key] = [unit, [now, 0.0, 0.0, 0.0, 0.0]]
        rec[0] = unit                                      # keep the latest capitalisation
        self._add({0: rec[1]}, 0, now, b, amount)

    def accepted(self, suggestion, text_before="", now=None):
        """The user picked a suggestion while the line read `text_before`: reinforce it in that context."""
        if not self.learning:
            return
        now = self.clock() if now is None else now
        b = bucket_of(now)
        amt = self.p.accept_bonus
        if getattr(suggestion, "kind", "word") == "sentence":
            self._remember_sentence(str(suggestion), now, b, amt)
        else:
            w = str(suggestion).strip().lower()
            if WORD_OK.match(w) and w not in self.blocked:
                toks, _, _ = self._parse(text_before)
                p1 = toks[-1] if toks else SENT_START
                p2 = toks[-2] if len(toks) >= 2 else (SENT_START if toks else None)
                if self._add(self.uni, w, now, b, amt):
                    bisect.insort(self._sorted, w)
                self._add(self.bi.setdefault(p1, {}), w, now, b, amt)
                if p2:
                    self._add(self.tri.setdefault(f"{p2} {p1}", {}), w, now, b, amt)
        self._cache = None

    # ================================================================ suggesting
    def _parse(self, text):
        m = re.search(r"[A-Za-z']+$", text)
        raw = m.group(0) if m else ""
        head = text[: len(text) - len(raw)]
        cut = max(head.rfind("."), head.rfind("?"), head.rfind("!"))
        toks = self._tokens(head[cut + 1:])
        return toks, raw, (not toks)

    @staticmethod
    def _case(w, raw_partial, at_start):
        if w == "i":
            return "I"
        if w.startswith("i'"):
            return "I" + w[1:]
        if at_start or raw_partial[:1].isupper():
            return w[:1].upper() + w[1:]
        return w

    def _word_scores(self, toks, partial, at_start, now, b):
        p = self.p
        p1 = toks[-1] if toks else SENT_START
        p2 = toks[-2] if len(toks) >= 2 else (SENT_START if toks else None)
        bi_d = self.bi.get(p1, {})
        tri_d = self.tri.get(f"{p2} {p1}", {}) if p2 else {}
        t1, top_uni = self._uni_info(now, b)
        t2 = sum(self._val(e, now, b) for e in bi_d.values())
        t3 = sum(self._val(e, now, b) for e in tri_d.values())

        cands = set()
        if partial:
            lo = bisect.bisect_left(self._sorted, partial)
            for i in range(lo, min(lo + 400, len(self._sorted))):
                if not self._sorted[i].startswith(partial):
                    break
                cands.add(self._sorted[i])
            cands.update(w for w in tri_d if w.startswith(partial))
            cands.update(w for w in bi_d if w.startswith(partial))
            cands.update(self.prior.with_prefix(partial, 40))
        else:
            cands.update(tri_d)
            cands.update(bi_d)
            cands.update(top_uni)
            cands.update(self.prior.top(150))
            if at_start:
                cands.update(STARTERS)
        cands.discard(partial)
        cands -= self.blocked
        if not partial and p1 != SENT_START and p1 not in bi_d.get(p1, {}):
            cands.discard(p1)                                 # "I need need" is never useful

        scores = {}
        for w in cands:
            if partial == "" and not WORD_OK.match(w):
                continue
            p0 = self.prior.p(w)
            if at_start and not partial and w in STARTERS:
                p0 += p.starter_mass
            e = self.uni.get(w)
            P = (( self._val(e, now, b) if e else 0.0) + p.mu1 * p0) / (t1 + p.mu1)
            e = bi_d.get(w)
            P = ((self._val(e, now, b) if e else 0.0) + p.mu2 * P) / (t2 + p.mu2)
            if p2:
                e = tri_d.get(w)
                P = ((self._val(e, now, b) if e else 0.0) + p.mu3 * P) / (t3 + p.mu3)
            scores[w] = P
        return scores

    def _sentence_matches(self, text, now, b):
        typed = _norm_sentence(text).lower()
        p = self.p
        if typed == "" and not self.sent:
            return []
        if typed and len(typed) < p.sentence_min_chars:
            return []
        scored = []
        for key, (orig, e) in self.sent.items():
            if key == typed or not key.startswith(typed):
                continue
            v = self._val(e, now, b)
            if typed == "" and v < p.sentence_min_uses_empty:
                continue
            scored.append((v, orig))
        scored.sort(reverse=True)
        return [Suggestion(orig, "sentence", 0) for _, orig in scored[: p.sentence_slots]]

    def suggest(self, text, n=5, now=None):
        now = self.clock() if now is None else now
        b = bucket_of(now)
        toks, raw, at_start = self._parse(text)
        out = self._sentence_matches(text, now, b)
        want = n - len(out)
        if want > 0:
            scores = self._word_scores(toks, raw.lower(), at_start, now, b)
            start = len(text) - len(raw)
            for w, _ in heapq.nlargest(want, scores.items(), key=lambda kv: (kv[1], kv[0])):
                out.append(Suggestion(self._case(w, raw, at_start), "word", start))
        return out[:n]

    # ================================================================ maintenance
    def forget(self, term):
        """Remove a word (and sentences containing it) and never suggest or learn it again."""
        w = term.strip().lower()
        removed = 0
        if not w:
            return 0
        self.blocked.add(w)
        if self.uni.pop(w, None) is not None:
            removed += 1
            i = bisect.bisect_left(self._sorted, w)
            if i < len(self._sorted) and self._sorted[i] == w:
                del self._sorted[i]
        self.bi.pop(w, None)
        for d in list(self.bi.values()):
            removed += d.pop(w, None) is not None
        for k in [k for k in self.tri if w in k.split()]:
            del self.tri[k]
        for d in self.tri.values():
            removed += d.pop(w, None) is not None
        for k in [k for k, (orig, _) in self.sent.items() if w in self._tokens(orig)]:
            del self.sent[k]
            removed += 1
        self._cache = None
        if self.autosave and self.path:
            self.save()
        return removed

    def unblock(self, term):
        self.blocked.discard(term.strip().lower())
        if self.autosave and self.path:
            self.save()

    def _prune(self, now):
        b = bucket_of(now)
        items = [(self._val(e, now, b), 0, w, None) for w, e in self.uni.items()]
        for p1, d in self.bi.items():
            items += [(self._val(e, now, b), 1, p1, w) for w, e in d.items()]
        for k, d in self.tri.items():
            items += [(self._val(e, now, b), 2, k, w) for w, e in d.items()]
        if len(items) > self.p.max_entries:
            items.sort(key=lambda x: x[0])
            for _, kind, k1, k2 in items[: len(items) - int(0.8 * self.p.max_entries)]:
                if kind == 0:
                    self.uni.pop(k1, None)
                else:
                    d = (self.bi if kind == 1 else self.tri).get(k1)
                    if d is not None:
                        d.pop(k2, None)
                        if not d:
                            del (self.bi if kind == 1 else self.tri)[k1]
            self._sorted = sorted(self.uni)
        if len(self.sent) > self.p.max_sentences:
            keep = sorted(self.sent.items(), key=lambda kv: self._val(kv[1][1], now, b), reverse=True)
            self.sent = dict(keep[: self.p.max_sentences])
        self._cache = None

    def reset(self):
        self._clear()
        if self.path and self.path.exists():
            self.path.unlink()

    def stats(self, top=10, now=None):
        now = self.clock() if now is None else now
        b = bucket_of(now)
        words = heapq.nlargest(top, ((self._val(e, now, b), w) for w, e in self.uni.items()))
        sents = heapq.nlargest(top, ((self._val(e, now, b), o) for o, e in self.sent.values()))
        return {"words": len(self.uni), "bigrams": sum(len(d) for d in self.bi.values()),
                "trigrams": sum(len(d) for d in self.tri.values()), "sentences": len(self.sent),
                "blocked": sorted(self.blocked),
                "top_words": [(w, round(v, 2)) for v, w in words],
                "top_sentences": [(s, round(v, 2)) for v, s in sents]}

    # ================================================================ persistence
    @staticmethod
    def _pack(e):
        return [int(e[0])] + [round(x, 3) for x in e[1:]]

    def save(self):
        if not self.path:
            return
        data = {"version": FORMAT_VERSION,
                "uni": {w: self._pack(e) for w, e in self.uni.items()},
                "bi": {p: {w: self._pack(e) for w, e in d.items()} for p, d in self.bi.items()},
                "tri": {k: {w: self._pack(e) for w, e in d.items()} for k, d in self.tri.items()},
                "sent": {k: [o, self._pack(e)] for k, (o, e) in self.sent.items()},
                "blocked": sorted(self.blocked)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)

    close = save

    @staticmethod
    def _entry(x):
        if not (isinstance(x, list) and len(x) == 5):
            raise ValueError("bad entry")
        return [float(v) for v in x]

    def _load(self):
        if not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if d.get("version") != FORMAT_VERSION:
                raise ValueError("unknown format")
            self.uni = {w: self._entry(e) for w, e in d["uni"].items()}
            self.bi = {p: {w: self._entry(e) for w, e in dd.items()} for p, dd in d["bi"].items()}
            self.tri = {k: {w: self._entry(e) for w, e in dd.items()} for k, dd in d["tri"].items()}
            self.sent = {k: [str(o), self._entry(e)] for k, (o, e) in d["sent"].items()}
            self.blocked = set(d.get("blocked", []))
            self._sorted = sorted(self.uni)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self._clear()                                   # damaged file: keep a backup, start fresh
            try:
                os.replace(self.path, self.path.with_name(self.path.name + ".bak"))
            except OSError:
                pass
