"""Keyboard layouts: lists of Key rectangles (screen pixels) for every mode."""
import math
from dataclasses import dataclass, field

import numpy as np

# Screen layout presets (fractions of the screen). 'large' is the default; 'xlarge' trades the text area and the
# number of suggestion slots for even bigger keys. Rows are TALLER than wide on purpose: vertical gaze error is the
# larger one with a webcam.
GEOMETRY = {
    "normal": dict(text=(0.02, 0.012, 0.98, 0.135), sug=(0.02, 0.148, 0.98, 0.25), kb=(0.02, 0.265, 0.98, 0.80),
                   ctrl=(0.02, 0.815, 0.98, 0.985), sug_slots=5, lines=2, gap=0.006),
    "large": dict(text=(0.015, 0.010, 0.985, 0.095), sug=(0.015, 0.105, 0.985, 0.185), kb=(0.015, 0.198, 0.985, 0.835),
                  ctrl=(0.015, 0.850, 0.985, 0.990), sug_slots=5, lines=2, gap=0.005),
    "xlarge": dict(text=(0.010, 0.008, 0.990, 0.080), sug=(0.010, 0.090, 0.990, 0.158), kb=(0.010, 0.170, 0.990, 0.858),
                   ctrl=(0.010, 0.870, 0.990, 0.992), sug_slots=3, lines=1, gap=0.004),
}
KEY_SIZES = tuple(GEOMETRY)

LETTER_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm,.?")
SYMBOL_ROWS = ("1234567890", ".,?!'\"-:;", "()/@#&+=%*")
PHRASE_COLS, PHRASE_ROWS = 4, 3
PHRASES_PER_PAGE = PHRASE_COLS * PHRASE_ROWS
VOICE_COLS, VOICE_ROWS = 3, 3
VOICES_PER_PAGE = VOICE_COLS * VOICE_ROWS


@dataclass(frozen=True)
class Key:
    id: str
    label: str
    action: str                 # 'char:a', 'space', 'speak', 'mode:phrases', ...
    rect: tuple                 # (x0, y0, x1, y1) pixels
    factor: float = 1.0         # multiplies the base dwell time
    min_dwell_s: float = 0.0    # absolute minimum dwell (not shortened by "faster" settings)
    style: str = "normal"
    repeat: bool = False

    @property
    def center(self):
        x0, y0, x1, y1 = self.rect
        return (x0 + x1) // 2, (y0 + y1) // 2

    def contains(self, x, y, inflate=0.0):
        x0, y0, x1, y1 = self.rect
        dx, dy = (x1 - x0) * inflate, (y1 - y0) * inflate
        return x0 - dx <= x < x1 + dx and y0 - dy <= y < y1 + dy


@dataclass
class LayoutContext:
    mode: str                   # letters | symbols | phrases | voices | rest | alert
    ui: object                  # UIConfig
    suggestions: list = field(default_factory=list)
    phrases: list = field(default_factory=list)
    page: int = 0
    speaking: bool = False      # SPEAK turns into STOP while speech is playing
    voices: list = field(default_factory=list)   # [(label, is_active), ...]
    rate_wpm: int = 170
    input_mode: str = "dwell"   # 'dwell' (gaze) | 'scan'  - decides the label of the INPUT key


class Layout:
    def __init__(self, mode, keys, text_rect, decor=(), info="", sig="", text_lines=2):
        self.mode, self.keys, self.text_rect, self.text_lines = mode, list(keys), text_rect, text_lines
        self.decor, self.info, self.sig = list(decor), info, sig
        self._by_id = {k.id: k for k in self.keys}

    def get(self, key_id):
        return self._by_id.get(key_id)

    def hit(self, x, y, inflate=0.0, prefer=None, snap=0.0):
        """Key under (x, y). `prefer` (the key being dwelled on) gets a larger hit-box; with `snap` > 0 a point in
        a gap or just outside the keys counts for the nearest key (within snap x the key's shorter side)."""
        if prefer is not None and prefer.contains(x, y, inflate):
            return prefer
        for k in self.keys:
            if k.contains(x, y):
                return k
        if snap > 0 and self.keys:
            best, best_d = None, None
            for k in self.keys:
                x0, y0, x1, y1 = k.rect
                d = float(np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)))
                if best_d is None or d < best_d:
                    best, best_d = k, d
            if best_d <= snap * min(best.rect[2] - best.rect[0], best.rect[3] - best.rect[1]):
                return best
        return None


# ------------------------------------------------------------------ geometry helpers
def _px(r, W, H):
    return round(r[0] * W), round(r[1] * H), round(r[2] * W), round(r[3] * H)


def _split_h(rect, weights, gap):
    x0, y0, x1, y1 = rect
    avail = (x1 - x0) - gap * (len(weights) - 1)
    out, x, total = [], float(x0), float(sum(weights))
    for w in weights:
        wpx = avail * w / total
        out.append((round(x), y0, round(x + wpx), y1))
        x += wpx + gap
    return out


def _split_v(rect, n, gap):
    x0, y0, x1, y1 = rect
    avail = (y1 - y0) - gap * (n - 1)
    hpx = avail / n
    return [(x0, round(y0 + i * (hpx + gap)), x1, round(y0 + i * (hpx + gap) + hpx)) for i in range(n)]


# ------------------------------------------------------------------ builders
def page_count(n_items, per_page=PHRASES_PER_PAGE):
    return max(1, math.ceil(n_items / per_page))


def build_layout(W, H, ctx, sig=""):
    ui = ctx.ui
    geo = GEOMETRY.get(getattr(ui, "key_size", "large"), GEOMETRY["large"])
    gap = max(2, int(geo["gap"] * W))
    text_rect = _px(geo["text"], W, H)
    keys, decor, info = [], [], ""

    def control_bar(spec):
        rects = _split_h(_px(geo["ctrl"], W, H), [s[0] for s in spec], gap)
        for r, (_, key) in zip(rects, spec):
            if key is None:
                decor.append(r)
            else:
                keys.append(Key(rect=r, **key))

    rest_key = dict(id="rest", label="REST", action="rest", factor=1.5, min_dwell_s=ui.rest_dwell_s)
    sos_key = dict(id="sos", label="SOS", action="sos", min_dwell_s=ui.sos_dwell_s, style="danger")

    if ctx.mode in ("letters", "symbols"):
        info = ("Click (blink or switch) when the key you want is lit..." if ctx.input_mode == "scan"
                else "Look at a key to type...")
        # suggestion slots
        n_slots = min(ui.suggestions, geo["sug_slots"])
        for i, r in enumerate(_split_h(_px(geo["sug"], W, H), [1] * n_slots, gap)):
            text = ctx.suggestions[i] if i < len(ctx.suggestions) else ""
            if text:
                keys.append(Key(id=f"s{i}", label=text, action=f"suggest:{i}", rect=r, style="suggest"))
            else:
                decor.append(r)
        # typing rows
        rows = LETTER_ROWS if ctx.mode == "letters" else SYMBOL_ROWS
        row_rects = _split_v(_px(geo["kb"], W, H), 4, gap)
        for ri in range(3):
            chars = list(rows[ri]) + (["<back>"] if ri == 1 else [])
            for r, ch in zip(_split_h(row_rects[ri], [1] * len(chars), gap), chars):
                if ch == "<back>":
                    keys.append(Key(id="back", label="DEL", action="back", rect=r, style="accent", repeat=True))
                else:
                    label = ch.upper() if ctx.mode == "letters" else ch
                    keys.append(Key(id=f"c{ord(ch)}", label=label, action=f"char:{ch}", rect=r))
        toggle = ("symbols", "123") if ctx.mode == "letters" else ("letters", "ABC")
        a, b, c = _split_h(row_rects[3], [1.5, 6, 1.7], gap)
        keys += [Key(id="toggle", label=toggle[1], action=f"mode:{toggle[0]}", rect=a, style="accent"),
                 Key(id="space", label="SPACE", action="space", rect=b),
                 Key(id="delword", label="DEL WORD", action="delword", rect=c, style="accent")]
        control_bar([
            (2.4, dict(id="speak", label="STOP", action="stop_speech", style="warn") if ctx.speaking
                  else dict(id="speak", label="SPEAK", action="speak", factor=1.2, style="go")),
            (1.5, dict(id="phrases", label="PHRASES", action="mode:phrases", style="accent")),
            (1.0, dict(id="clear", label="CLEAR", action="clear", factor=1.6,
                       min_dwell_s=ui.clear_dwell_s, style="warn")),
            (1.0, dict(id="undo", label="UNDO", action="undo")),
            (1.0, rest_key),
            (1.0, sos_key)])

    elif ctx.mode == "phrases":
        pages = page_count(len(ctx.phrases))
        page = min(max(ctx.page, 0), pages - 1)
        info = f"Quick phrases - look at one to speak it  (page {page + 1}/{pages})"
        grid = _split_v(_px(geo["kb"], W, H), PHRASE_ROWS, gap)
        cells = [c for row in grid for c in _split_h(row, [1] * PHRASE_COLS, gap)]
        for slot, r in enumerate(cells):
            idx = page * PHRASES_PER_PAGE + slot
            if idx < len(ctx.phrases):
                keys.append(Key(id=f"p{slot}", label=ctx.phrases[idx], action=f"phrase:{idx}", rect=r,
                                factor=1.4, style="phrase"))
            else:
                decor.append(r)
        control_bar([
            (1.6, dict(id="back_kb", label="BACK TO KEYBOARD", action="mode:letters", style="accent")),
            (1.0, dict(id="prev", label="PREV", action="page:-1") if page > 0 else None),
            (1.0, dict(id="next", label="NEXT", action="page:+1") if page < pages - 1 else None),
            (1.3, dict(id="repeat", label="REPEAT", action="repeat", style="go")),
            (1.1, dict(id="voice", label="VOICE", action="mode:voices", style="accent")),
            (1.1, dict(id="input", label="SCAN" if ctx.input_mode == "dwell" else "GAZE", action="input:toggle",
                       min_dwell_s=ui.rest_dwell_s, style="accent")),
            (1.0, rest_key),
            (1.0, sos_key)])

    elif ctx.mode == "voices":
        pages = page_count(len(ctx.voices), VOICES_PER_PAGE)
        page = min(max(ctx.page, 0), pages - 1)
        info = f"Choose a voice (page {page + 1}/{pages})   speed {ctx.rate_wpm} wpm"
        grid = _split_v(_px(geo["kb"], W, H), VOICE_ROWS, gap)
        cells = [c for row in grid for c in _split_h(row, [1] * VOICE_COLS, gap)]
        for slot, r in enumerate(cells):
            idx = page * VOICES_PER_PAGE + slot
            if idx < len(ctx.voices):
                label, active = ctx.voices[idx]
                keys.append(Key(id=f"v{slot}", label=("* " if active else "") + label, action=f"voice:{idx}",
                                rect=r, factor=1.4, style="go" if active else "phrase"))
            else:
                decor.append(r)
        control_bar([
            (1.8, dict(id="back_ph", label="BACK", action="mode:phrases", style="accent")),
            (1.1, dict(id="prev", label="PREV", action="page:-1") if page > 0 else None),
            (1.1, dict(id="next", label="NEXT", action="page:+1") if page < pages - 1 else None),
            (1.3, dict(id="slower", label="SLOWER", action="rate:-1")),
            (1.3, dict(id="faster", label="FASTER", action="rate:+1")),
            (1.0, rest_key),
            (1.0, sos_key)])

    elif ctx.mode == "rest":
        info = "Resting"
        keys.append(Key(id="wake", label="WAKE", action="wake", rect=_px((0.30, 0.28, 0.70, 0.66), W, H),
                        min_dwell_s=ui.wake_dwell_s, style="go"))
        keys.append(Key(id="sos", rect=_px((0.74, 0.82, 0.98, 0.985), W, H), label="SOS", action="sos",
                        min_dwell_s=ui.sos_dwell_s, style="danger"))

    elif ctx.mode == "alert":
        info = "ALARM ON"
        keys.append(Key(id="cancel_alert", label="CANCEL ALARM", action="cancel_alert",
                        rect=_px((0.25, 0.35, 0.75, 0.70), W, H), min_dwell_s=ui.cancel_alert_dwell_s,
                        style="go"))
    else:
        raise ValueError(f"unknown mode {ctx.mode}")
    return Layout(ctx.mode, keys, text_rect, decor, info, sig, text_lines=geo["lines"])
