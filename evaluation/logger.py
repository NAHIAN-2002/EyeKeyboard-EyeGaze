"""Session event log (JSON lines) for evaluation. Local only; typed text is NOT stored unless asked.

Each line: {"event": name, "t": monotonic seconds, ...}. Text fields ('text', 'target', 'typed') are replaced
by their length unless log_text=True. Logging can never crash the keyboard: write errors just stop logging.
"""
import json
import threading
import time
from pathlib import Path

from config import DATA_DIR

LOG_DIR = DATA_DIR / "logs"
TEXT_FIELDS = ("text", "target", "typed")


class EventLogger:
    def __init__(self, directory=LOG_DIR, log_text=False, label="", header=None, keep_sessions=60,
                 mono=time.monotonic, wall=time.time):
        self.dir, self.log_text, self.mono = Path(directory), log_text, mono
        self.failed = False
        self.path = None
        self._f = None
        self._lock = threading.Lock()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(wall()))
            path, n = self.dir / f"session_{stamp}.jsonl", 1
            while path.exists():
                n += 1
                path = self.dir / f"session_{stamp}-{n}.jsonl"
            self.path = path
            self._f = open(path, "a", encoding="utf-8")
            self._prune(keep_sessions)
        except OSError:
            self.failed = True
        start = {"label": label, "wall": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall())),
                 "log_text": log_text}
        start.update(header or {})
        self.log("session_start", start)

    # ------------------------------------------------------------------
    def _clean(self, data):
        out = {}
        for k, v in data.items():
            if k in TEXT_FIELDS and isinstance(v, str):
                if self.log_text:
                    out[k] = v[:300]
                else:
                    out.setdefault("chars" if k == "text" else f"{k}_chars", len(v))
            elif isinstance(v, str):
                out[k] = v[:120]
            elif isinstance(v, (int, float, bool)) or v is None:
                out[k] = v
            else:
                out[k] = str(v)[:120]
        return out

    def log(self, name, data=None):
        """Record one event. Safe to call from any thread."""
        if self.failed or self._f is None:
            return
        data = dict(data or {})
        t = data.pop("t", None)
        rec = {"event": name, "t": round(self.mono() if t is None else float(t), 3)}
        rec.update(self._clean(data))
        try:
            with self._lock:
                self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._f.flush()
        except (OSError, ValueError):
            self.failed = True

    def close(self):
        if self._f is not None:
            self.log("session_end")
            with self._lock:
                try:
                    self._f.close()
                except OSError:
                    pass
                self._f = None

    # ------------------------------------------------------------------
    def _prune(self, keep):
        files = sorted(self.dir.glob("session_*.jsonl"))
        for old in files[: max(0, len(files) - keep)]:
            try:
                old.unlink()
            except OSError:
                pass


def load_events(path):
    """Read a session file; damaged lines are skipped."""
    events = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                    if isinstance(e, dict) and "event" in e and "t" in e:
                        events.append(e)
                except ValueError:
                    continue
    except OSError:
        pass
    return events


def list_sessions(directory=LOG_DIR):
    d = Path(directory)
    return sorted(d.glob("session_*.jsonl")) if d.exists() else []
