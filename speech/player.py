"""Audio playback for synthesized (cloned) voices. Needs `sounddevice` (PortAudio)."""
import importlib.util

import numpy as np


class AudioPlayer:
    def __init__(self):
        self._sd = None

    def available(self):
        return importlib.util.find_spec("sounddevice") is not None

    def _load(self):
        if self._sd is None:
            import sounddevice as sd
            self._sd = sd
        return self._sd

    def play(self, samples, sr, cancel):
        """Blocks until playback ends or stop() is called from another thread."""
        if cancel.is_set():
            return
        sd = self._load()
        sd.play(np.asarray(samples, dtype=np.float32), int(sr))
        sd.wait()

    def stop(self):
        try:
            if self._sd is not None:
                self._sd.stop()
        except Exception:
            pass
