"""Audio helpers (stdlib + numpy only; scipy/soundfile/ffmpeg are used if present)."""
import shutil
import subprocess
import tempfile
import wave
from math import gcd
from pathlib import Path

import numpy as np


def _pcm_to_float(raw, width, channels):
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    return x.reshape(-1, channels)


def _load_wav(path):
    with wave.open(str(path), "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    return _pcm_to_float(raw, width, ch).mean(axis=1), sr


def load_audio(path):
    """Read WAV/MP3/M4A/OGG/FLAC... -> (mono float32 array, sample rate)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return _load_wav(path)
    except (wave.Error, EOFError):
        pass
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except Exception:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.wav"
            r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "24000",
                                str(out)], capture_output=True)
            if r.returncode == 0 and out.exists():
                return _load_wav(out)
    raise RuntimeError(f"Cannot read '{path.name}'. Convert it to WAV, or install ffmpeg "
                       f"(or `pip install soundfile`).")


def write_wav(path, x, sr):
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def resample(x, sr_in, sr_out):
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or len(x) == 0:
        return x
    try:
        from scipy.signal import resample_poly
        g = gcd(int(sr_in), int(sr_out))
        return resample_poly(x, int(sr_out) // g, int(sr_in) // g).astype(np.float32)
    except ImportError:
        pass
    if sr_out < sr_in:                                     # crude anti-alias filter
        k = int(round(sr_in / sr_out))
        if k > 1:
            x = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
    n_out = max(1, int(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def trim_silence(x, sr, pad_s=0.15):
    """Cut leading/trailing silence (energy based). Returns an empty array for pure silence."""
    x = np.asarray(x, dtype=np.float32)
    frame = max(1, int(0.02 * sr))
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))
    ref = float(np.percentile(rms, 95))
    if ref < 1e-4:
        return x[:0]
    idx = np.where(rms > max(ref * 0.05, 1e-4))[0]
    start = max(0, int(idx[0]) * frame - int(pad_s * sr))
    end = min(len(x), (int(idx[-1]) + 1) * frame + int(pad_s * sr))
    return x[start:end]


def prepare_reference_audio(paths, out_dir, target_sr=24000, max_clip_s=20.0, max_clips=3,
                            min_clip_s=1.5, min_total_s=6.0):
    """Clean old recordings into short mono reference clips for voice cloning.

    Returns (list of written file names, total seconds). Raises ValueError if there is not enough speech.
    """
    out_dir = Path(out_dir)
    clips, problems = [], []
    for p in paths:
        try:
            x, sr = load_audio(p)
        except (OSError, RuntimeError, ValueError) as e:
            problems.append(str(e))
            continue
        x = trim_silence(resample(x, sr, target_sr), target_sr)
        if len(x) < min_clip_s * target_sr:
            problems.append(f"'{Path(p).name}': too little speech")
            continue
        cap = int(max_clip_s * target_sr)
        if len(x) > cap:                                   # keep the middle (intros/outros are often noisy)
            mid = len(x) // 2
            x = x[mid - cap // 2: mid + cap // 2]
        peak = float(np.max(np.abs(x)))
        clips.append(x / peak * 0.95 if peak > 0 else x)
    if not clips:
        raise ValueError("No usable recordings. " + "; ".join(problems))
    clips = sorted(clips, key=len, reverse=True)[:max_clips]
    total = sum(len(c) for c in clips) / target_sr
    if total < min_total_s:
        raise ValueError(f"Only {total:.1f} s of speech found; at least {min_total_s:.0f} s of clear speech is "
                         f"needed (10-30 s is best).")
    names = []
    for i, c in enumerate(clips, 1):
        name = f"ref_{i}.wav"
        write_wav(out_dir / name, c, target_sr)
        names.append(name)
    return names, total
