"""KeyboardApp: ties gaze samples, dwell selection, typing state, services and drawing together."""
import time

from collections import deque

from config import PHRASES_FILE, UIConfig
from inputs import BlinkDetector, ClickEvent, Scanner
from .dwell import DwellResult, DwellSelector
from .layout import VOICES_PER_PAGE, LayoutContext, build_layout, page_count
from .quick_phrases import PhraseBook
from .render import Renderer
from .services import ConsoleServices
from .state import KeyboardState
from .suggest import BasicSuggester

PREVIEW_TEXT = "Hello, this is my voice."
TEXT_KINDS = {"char", "space", "back", "delword", "clear", "undo", "suggest"}


class KeyboardApp:
    def __init__(self, cfg, ui_cfg=None, services=None, suggester=None, phrases=None):
        self.cfg = cfg
        self.ui = ui_cfg or UIConfig()
        self.services = services or ConsoleServices()
        self.suggester = suggester or BasicSuggester()
        self.phrases = phrases if phrases is not None else PhraseBook()
        self.state = KeyboardState(self.suggester, self.ui)
        self.dwell = DwellSelector(self.ui)
        self.renderer = Renderer(cfg.screen_width, cfg.screen_height)
        self.flashes = {}
        self.toast = ("", 0.0)
        self.dwell_view = DwellResult()
        self.last_sample = None
        self._layout = None
        self._layout_sig = None
        self._last_activity = None
        self._voices = []
        self.input_mode = self.ui.input_mode           # 'dwell' (gaze) or 'scan' (blink / switch)
        self.scanner = Scanner(self.ui)
        self.blink = BlinkDetector(cfg)
        self._clicks = []                              # switch presses waiting for the next update()
        self._presses = deque(maxlen=4)                # recent switch presses (dwell mode: 2 quick = scan)
        self.observers = []                            # callables(name, data), e.g. evaluation.EventLogger.log
        self._forward = isinstance(getattr(self.services, "listeners", None), list)
        if self._forward:                              # services-originated events (speech errors) reach observers too
            self.services.listeners.append(self._notify)
        self.study = None
        self._study_keys = 0
        self._tracking = True

    # ---------- layout ----------
    def _svc(self, name, *args, default=None):
        """Call an optional method of the services object."""
        fn = getattr(self.services, name, None)
        return fn(*args) if callable(fn) else default

    @property
    def layout(self):
        s = self.state
        speaking = bool(self._svc("is_speaking", default=False))
        sig = (s.mode, s.page, s.version, speaking)
        if sig != self._layout_sig:
            active = self._svc("voice_id", default="")
            voices = [(v.short_name, v.id == active) for v in self._voices]
            ctx = LayoutContext(s.mode, self.ui, [x.label for x in s.suggestions], list(self.phrases.phrases), s.page,
                                speaking=speaking, voices=voices, input_mode=self.input_mode,
                                rate_wpm=int(getattr(self.services, "rate_wpm", 170)))
            self._layout = build_layout(self.cfg.screen_width, self.cfg.screen_height, ctx, sig=str(sig))
            self._layout_sig = sig
        return self._layout

    # ---------- main per-frame entry points ----------
    def switch(self, kind="select", t=None):
        """An external switch / key press (Space, Enter...). kind: 'select' or 'next' (step scanning)."""
        self._clicks.append(ClickEvent(time.monotonic() if t is None else t, kind, "switch"))

    def set_input_mode(self, mode, now=0.0):
        if mode not in ("dwell", "scan") or mode == self.input_mode:
            return
        self.input_mode = mode
        self.dwell.reset()
        self.scanner.reset()
        self.blink.reset()
        self._presses.clear()
        self.state._bump()
        self._emit("input_mode", t=now, mode=mode)
        self._say("Scanning: blink or press the switch" if mode == "scan" else "Gaze mode", now)

    def update(self, sample):
        """Process one GazeSample (no drawing)."""
        now = sample.t
        self.last_sample = sample
        if self._last_activity is None:
            self._last_activity = now
        if sample.input_enabled != self._tracking:
            self._tracking = sample.input_enabled
            self._emit("tracking", t=now, enabled=bool(sample.input_enabled), reason=sample.reason)
        clicks, self._clicks = self._clicks, []
        ear = getattr(sample, "ear", None)
        blink = self.blink.update(now, ear) if self.ui.blink_select else None
        if blink is not None:
            clicks.append(blink)

        if self.input_mode == "scan":
            self.dwell_view = DwellResult()
            key = self.scanner.update(now, self.layout, clicks)
            if key is not None:
                self._emit("scan_select", t=now, id=key.id)
                self._activate(key, now)
        else:
            self._dwell_step(sample, now, [c for c in clicks if c.source == "switch"])

        if self.state.mode in ("letters", "symbols", "phrases") and self.dwell_view.event is None and \
                self.ui.auto_rest_s > 0 and now - self._last_activity > self.ui.auto_rest_s:
            self.enter_rest(now)
        err = self._svc("pop_error", default="")
        if err:
            self._say("Speech problem: " + err[:60], now)
        elif self._svc("status", default="idle") == "preparing":
            self._say("Preparing voice...", now)

    def _dwell_step(self, sample, now, switch_clicks):
        for c in switch_clicks:                                   # two quick presses = start scanning
            if c.kind != "select":
                continue
            self._presses.append(c.t)
            if len(self._presses) >= 2 and self._presses[-1] - self._presses[-2] <= 1.0:
                self.set_input_mode("scan", now)
                return
            self._say("Press twice quickly to start scanning", now)
        self.dwell_view = self.dwell.update(now, sample.x, sample.y, sample.input_enabled,
                                            self.layout, self.state.dwell_scale)
        if self.dwell_view.event is not None:
            self._activate(self.dwell_view.event, now)

    def render(self, now=None):
        if now is None:
            now = self.last_sample.t if self.last_sample is not None else time.monotonic()
        scan = self.scanner.view() if self.input_mode == "scan" else None
        return self.renderer.draw(self.state, self.layout, self.dwell_view, self.last_sample, now,
                                  self.flashes, self.toast, self.ui.show_gaze_dot, scan)

    def step(self, sample):
        self.update(sample)
        return self.render(sample.t)

    # ---------- actions ----------
    def _notify(self, name, data):
        for fn in list(self.observers):
            try:
                fn(name, data)
            except Exception:
                pass

    def add_observer(self, fn):
        self.observers.append(fn)

    def _emit(self, name, **data):
        fn = getattr(self.services, "on_event", None)
        if fn:
            fn(name, data)                             # ConsoleServices forwards to self._notify
        if not self._forward:
            self._notify(name, data)

    def _say(self, text, now):
        self.toast = (text, now + self.ui.toast_s)

    def enter_rest(self, now=0.0):
        self.state.set_mode("rest")
        self.dwell.reset()
        self._emit("rest", t=now)

    def _activate(self, key, now):
        st = self.state
        self._last_activity = now
        self.flashes[key.id] = now + self.ui.flash_s
        kind, _, arg = key.action.partition(":")
        if self.study is not None and kind in TEXT_KINDS:
            self.study.note_key(now)
            self._study_keys += 1

        if kind == "char":
            st.type_char(arg)
        elif kind == "space":
            st.space()
        elif kind == "back":
            st.backspace()
        elif kind == "delword":
            st.delete_word()
        elif kind == "clear":
            st.clear()
        elif kind == "undo":
            st.undo()
        elif kind == "suggest":
            i = int(arg)
            if 0 <= i < len(st.suggestions):
                picked, before = st.suggestions[i], st.text
                st.accept_suggestion(i)
                accepted = getattr(self.suggester, "accepted", None)
                if callable(accepted):
                    accepted(picked, before)
                self._emit("suggestion", t=now, kind=picked.kind, text=str(picked))
        elif kind == "speak" and self.study is not None:
            self._study_submit(now)
        elif kind == "speak":
            text = st.text.strip()
            if text:
                self.services.speak(text)
                self.suggester.learn(text)
                st.spoken.append(text)
                self._emit("speak", t=now, text=text, source="typed")
                self._say("Speaking: " + text, now)
            else:
                self._say("Nothing to speak yet", now)
        elif kind == "input":
            self.set_input_mode("scan" if self.input_mode == "dwell" else "dwell", now)
        elif kind == "stop_speech":
            self._svc("stop_speech")
            self._emit("stop_speech", t=now)
        elif kind == "repeat":
            if st.spoken:
                self.services.speak(st.spoken[-1])
                self._emit("speak", t=now, text=st.spoken[-1], source="repeat")
                self._say("Repeating: " + st.spoken[-1], now)
            else:
                self._say("Nothing spoken yet", now)
        elif kind == "voice":
            idx = int(arg)
            if 0 <= idx < len(self._voices):
                v = self._voices[idx]
                try:
                    self.services.set_voice(v.id)
                except ValueError:
                    self._say("Voice not available", now)
                else:
                    st._bump()
                    self.services.speak(PREVIEW_TEXT)
                    self._emit("voice", t=now, id=v.id)
                    self._say("Voice: " + v.short_name, now)
        elif kind == "rate":
            self._svc("adjust_rate", int(arg))
            st._bump()
            self.services.speak(PREVIEW_TEXT)
            self._say(f"Speed {getattr(self.services, 'rate_wpm', '')} wpm", now)
        elif kind == "phrase":
            idx = int(arg)
            if 0 <= idx < len(self.phrases):
                phrase = self.phrases[idx]
                self.services.speak(phrase)
                st.spoken.append(phrase)
                self._emit("speak", t=now, text=phrase, source="phrase")
                self._say("Speaking: " + phrase, now)
        elif kind == "mode":
            if arg == "voices":
                self._voices = list(self._svc("list_voices", default=[]))
            st.set_mode(arg)
            self.dwell.reset()
            self._emit("mode", t=now, mode=arg)
        elif kind == "page":
            n_pages = (page_count(len(self._voices), VOICES_PER_PAGE) if st.mode == "voices"
                       else page_count(len(self.phrases)))
            st.set_page(st.page + int(arg), n_pages)
            self.dwell.reset()
        elif kind == "rest":
            self.enter_rest(now)
        elif kind == "wake":
            st.set_mode("letters")
            self.dwell.reset()
            self._emit("wake", t=now)
        elif kind == "sos":
            st.set_mode("alert")
            self.dwell.reset()
            self.services.sos_start()
            self._emit("sos", t=now)
        elif kind == "cancel_alert":
            self.services.sos_stop()
            st.set_mode("letters")
            self.dwell.reset()
            self._emit("sos_cancel", t=now)
        self._emit("key", t=now, id=key.id, action=key.action, text_len=len(st.text))

    # ---------- study (copy-typing task for evaluation) ----------
    def start_study(self, study, now=0.0):
        self.study, self._study_keys = study, 0
        study.start(now)
        self.state.reset_text(banner=study.banner())
        self._emit("study_start", t=now, items=len(study.phrases))

    def _study_submit(self, now):
        st, study = self.state, self.study
        text = st.text.strip()
        if study.finished:
            self._say("Study complete - thank you!", now)
            return
        if not text:
            self._say("Type the phrase first, then press SPEAK to submit", now)
            return
        result = study.submit(text, now, self._study_keys)
        self._emit("study_item", t=now, **result)
        self._study_keys = 0
        st.reset_text(banner=study.banner())
        self._say("Study complete - thank you!" if study.finished else f"Submitted ({study.done}/{len(study.phrases)})", now)

    # ---------- caregiver controls (keyboard shortcuts in the runner) ----------
    def say(self, text):
        """Show a short message on screen (toast)."""
        self._say(text, self.last_sample.t if self.last_sample else time.monotonic())

    def set_key_size(self, size):
        from .layout import KEY_SIZES
        if size not in KEY_SIZES or size == self.ui.key_size:
            return self.ui.key_size
        self.ui.key_size = size
        self.dwell.reset()
        self.scanner.reset()
        self.state._bump()
        self.say(f"Key size: {size}")
        self._emit("key_size", t=self.last_sample.t if self.last_sample else 0.0, size=size)
        return size

    def cycle_key_size(self):
        from .layout import KEY_SIZES
        return self.set_key_size(KEY_SIZES[(KEY_SIZES.index(self.ui.key_size) + 1) % len(KEY_SIZES)])

    def adjust_dwell(self, delta):
        """Positive = slower. Dwell time (gaze mode) is clamped to 0.5x-3x; in scan mode this changes the scan step."""
        if self.input_mode == "scan":
            step = self.scanner.adjust(delta * 5)                 # 0.1 key press = 0.5 s
            self._say(f"Scan step {step:.1f} s", self.last_sample.t if self.last_sample else time.monotonic())
            return
        self.state.dwell_scale = min(3.0, max(0.5, round(self.state.dwell_scale + delta, 2)))
        self._say(f"Dwell time x{self.state.dwell_scale:.2f}", self.last_sample.t if self.last_sample else time.monotonic())

    def close(self):
        if callable(getattr(self.suggester, "save", None)):
            try:
                self.suggester.save()
            except OSError:
                pass
        if callable(getattr(self.services, "close", None)):
            self.services.close()
        elif getattr(self.services, "alarm", None) is not None:
            self.services.alarm.stop()
