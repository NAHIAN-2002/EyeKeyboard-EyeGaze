"""OpenCV renderer for the keyboard. Pure drawing: no gaze or state logic lives here.

Note: cv2's built-in fonts are ASCII only. Bangla/other scripts need a Pillow or Qt renderer
(this class is the only place that would change).
"""
import cv2
import numpy as np

from gaze.presence import REASON_TEXT

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DIM = (240, 240, 240), (150, 150, 150), (90, 90, 90)
BG, REST_BG = (22, 22, 22), (10, 10, 10)
GREEN, RED, AMBER = (90, 210, 90), (60, 60, 235), (0, 190, 255)
STYLE = {"normal": (66, 66, 66), "accent": (112, 86, 62), "suggest": (84, 66, 48), "go": (72, 140, 62),
         "warn": (42, 108, 190), "danger": (52, 52, 178), "phrase": (98, 82, 60)}


def wrap_text(text, max_w, scale, thick=2):
    """Greedy word wrap using cv2 text metrics."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = word if cur == "" else cur + " " + word
        if cur and cv2.getTextSize(trial, FONT, scale, thick)[0][0] > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return lines


class Renderer:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self._ref_h = cv2.getTextSize("H", FONT, 1.0, 2)[0][1]
        self._base, self._base_sig, self._cursor = None, None, None
        self._fit_cache = {}

    # ---------- text fitting ----------
    def _fit(self, label, w, h):
        key = (label, w, h)
        if key in self._fit_cache:
            return self._fit_cache[key]
        best = None
        words = label.split(" ")
        options = [[label]]
        if len(words) > 1:
            mid = max(1, len(words) // 2)
            options.append([" ".join(words[:mid]), " ".join(words[mid:])])
        for lines in options:
            widest = max(cv2.getTextSize(l, FONT, 1.0, 2)[0][0] for l in lines)
            line_h = h * 0.8 / len(lines)
            scale = min(w * 0.86 / widest, line_h * 0.55 / self._ref_h, h * 0.42 / self._ref_h)
            if best is None or scale > best[1]:
                best = (lines, scale)
        if len(self._fit_cache) > 500:
            self._fit_cache.clear()
        self._fit_cache[key] = best
        return best

    def _label(self, img, rect, label, color=WHITE):
        x0, y0, x1, y1 = rect
        lines, scale = self._fit(label, x1 - x0, y1 - y0)
        thick = max(1, int(scale * 2))
        line_h = int(self._ref_h * scale * 1.6)
        block_top = (y0 + y1) // 2 - (line_h * len(lines)) // 2
        top = block_top + (line_h + int(self._ref_h * scale)) // 2
        for i, line in enumerate(lines):
            tw = cv2.getTextSize(line, FONT, scale, thick)[0][0]
            cv2.putText(img, line, ((x0 + x1 - tw) // 2, top + i * line_h), FONT, scale, color, thick, cv2.LINE_AA)

    def _text(self, img, text, org, scale, color=WHITE, thick=2):
        cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)

    def _centered(self, img, text, y, scale, color=WHITE, thick=2):
        tw = cv2.getTextSize(text, FONT, scale, thick)[0][0]
        self._text(img, text, ((self.W - tw) // 2, y), scale, color, thick)

    @staticmethod
    def _blend(img, rect, color, alpha):
        x0, y0, x1, y1 = rect
        roi = img[max(y0, 0):y1, max(x0, 0):x1]
        if roi.size:
            cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0, dst=roi)

    # ---------- static layer ----------
    def _build_base(self, state, layout, phase):
        W, H = self.W, self.H
        bg = REST_BG if layout.mode == "rest" else (RED_DARK if layout.mode == "alert" and phase else BG)
        img = np.full((H, W, 3), bg, np.uint8)
        for r in layout.decor:
            cv2.rectangle(img, (r[0], r[1]), (r[2], r[3]), (38, 38, 38), 1)
        for k in layout.keys:
            x0, y0, x1, y1 = k.rect
            cv2.rectangle(img, (x0, y0), (x1, y1), STYLE[k.style], -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (20, 20, 20), 1)
            self._label(img, k.rect, k.label)

        self._cursor = None
        tx0, ty0, tx1, ty1 = layout.text_rect
        if layout.mode in ("letters", "symbols"):
            cv2.rectangle(img, (tx0, ty0), (tx1, ty1), (34, 34, 34), -1)
            h = ty1 - ty0
            top, n_lines = ty0, getattr(layout, 'text_lines', 2)
            if state.banner:                                      # study mode: target phrase above the typed text
                bscale = (h * 0.36) / self._ref_h
                self._text(img, state.banner[:90], (tx0 + 20, ty0 + int(h * 0.38)), bscale, AMBER, 1)
                top, n_lines = ty0 + int(h * 0.46), 1
            if state.text:
                line_h = (ty1 - top) // n_lines
                scale = (line_h * 0.62) / self._ref_h
                thick = max(1, int(scale * 2))
                lines = wrap_text(state.text, (tx1 - tx0) - 40, scale, thick)[-n_lines:]
                for i, line in enumerate(lines):
                    y = top + line_h * (i + 1) - int(line_h * 0.22)
                    self._text(img, line, (tx0 + 20, y), scale, WHITE, thick)
                last_w = cv2.getTextSize(lines[-1], FONT, scale, thick)[0][0]
                y_base = top + line_h * len(lines) - int(line_h * 0.22)
                self._cursor = (tx0 + 20 + last_w + 4, y_base - int(self._ref_h * scale), y_base)
            else:
                self._text(img, layout.info or "Look at a key to type...", (tx0 + 20, (ty0 + ty1) // 2 + 10), 1.0, DIM, 2)
        elif layout.mode in ("phrases", "voices"):
            self._text(img, layout.info, (tx0 + 10, (ty0 + ty1) // 2 + 10), 1.0, GREY, 2)
        elif layout.mode == "rest":
            self._centered(img, "Resting", int(H * 0.14), 1.6, GREY, 3)
            self._centered(img, "Look at WAKE for 3 seconds to continue", int(H * 0.76), 1.0, DIM, 2)
        elif layout.mode == "alert":
            self._centered(img, "ALARM ON", int(H * 0.20), 2.4, WHITE, 5)
            self._centered(img, "Look at CANCEL ALARM to stop", int(H * 0.82), 1.1, WHITE, 2)
        return img

    # ---------- per-frame drawing ----------
    def draw(self, state, layout, dwell, sample, now, flashes, toast, show_gaze=True, scan=None):
        phase = int(now * 2) % 2 if layout.mode == "alert" else 0
        sig = (layout.sig, phase)
        if sig != self._base_sig or self._base is None:
            self._base, self._base_sig = self._build_base(state, layout, phase), sig
        img = self._base.copy()

        for kid, until in flashes.items():                       # selection flash
            k = layout.get(kid)
            if k is not None and until > now:
                self._blend(img, k.rect, GREEN, 0.55)

        k = layout.get(dwell.active_id) if dwell.active_id else None
        if k is not None:                                       # hover highlight + progress ring
            self._blend(img, k.rect, WHITE, 0.16)
            if dwell.progress > 0.02:
                x0, y0, x1, y1 = k.rect
                r = int(min(x1 - x0, y1 - y0) * 0.34)
                th = max(3, int(r * 0.22))
                color = GREEN if dwell.progress >= 1.0 else AMBER
                cv2.ellipse(img, k.center, (r, r), 0, -90, -90 + int(360 * dwell.progress), color, th, cv2.LINE_AA)

        if self._cursor and int(now * 2) % 2 == 0 and layout.mode in ("letters", "symbols"):
            x, ya, yb = self._cursor
            cv2.line(img, (x, ya), (x, yb), WHITE, 3)

        if scan is not None:                                     # scanning highlight (blink / switch mode)
            self._draw_scan(img, layout, scan, now)

        tx0, ty0, tx1, ty1 = layout.text_rect
        paused = sample is not None and not sample.input_enabled and scan is None
        if toast[0] and toast[1] > now:
            self._status(img, toast[0], tx1, ty0, AMBER)
        elif layout.mode in ("letters", "symbols", "phrases", "voices"):
            if paused:
                self._status(img, REASON_TEXT.get(sample.reason, sample.reason), tx1, ty0, RED)
            elif scan is not None:
                self._status(img, "Scanning (sleeping - click to wake)" if scan.sleeping else "Scanning",
                             tx1, ty0, AMBER)
            elif sample is not None:
                self._status(img, "Tracking" if sample.calibrated else "Not calibrated", tx1, ty0, GREEN)

        if paused and layout.mode != "alert":
            if layout.mode != "rest":
                self._blend(img, (0, 0, self.W, self.H), (0, 0, 0), 0.62)
            self._centered(img, REASON_TEXT.get(sample.reason, sample.reason), self.H // 2, 1.5, RED, 3)
            self._centered(img, "Input paused - look at the screen to continue", self.H // 2 + 60, 0.9, GREY, 2)
        elif show_gaze and scan is None and sample is not None and sample.input_enabled:
            cv2.circle(img, (int(sample.x), int(sample.y)), 14, AMBER, 2, cv2.LINE_AA)
        return img

    def _draw_scan(self, img, layout, scan, now):
        if scan.level == "idle":
            return
        if scan.row_rect is not None:
            x0, y0, x1, y1 = scan.row_rect
            if scan.level == "row":
                self._blend(img, scan.row_rect, AMBER, 0.28)
            cv2.rectangle(img, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), AMBER, 5 if scan.level == "row" else 2)
        k = layout.get(scan.key_id) if scan.key_id else None
        if k is None:
            return
        x0, y0, x1, y1 = k.rect
        if scan.level == "confirm":
            col = GREEN if int(now * 3) % 2 == 0 else AMBER
            self._blend(img, k.rect, col, 0.5)
            cv2.rectangle(img, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), col, 6)
            self._blend(img, (0, int(self.H * 0.44), self.W, int(self.H * 0.56)), (0, 0, 0), 0.7)
            self._centered(img, f"Select again to confirm: {k.label}  ({scan.confirm_left:.0f}s)",
                           int(self.H * 0.52), 1.1, WHITE, 2)
        else:
            self._blend(img, k.rect, AMBER, 0.5)
            cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), AMBER, 6)

    def _status(self, img, text, right, top, color):
        scale = 0.7
        tw = cv2.getTextSize(text, FONT, scale, 2)[0][0]
        self._text(img, text, (right - tw - 12, top + 28), scale, color, 2)


RED_DARK = (30, 30, 150)
