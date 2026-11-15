"""Evaluation metrics computed from the event log of one session.

Definitions (standard text-entry measures):
  WPM   = ((characters - 1) / 5) / minutes, for a typed sentence from its first key press to SPEAK.
  KSPC  = key presses (incl. corrections and suggestion picks) per output character.
  KSR   = keystroke saving rate = 1 - KSPC; positive = prediction saved effort.
  correction rate = share of key presses that were corrections (DEL, DEL WORD, UNDO, CLEAR).
  error rate (study mode only) = MSD / max(len(target), len(typed)), MSD = minimum string distance.
"""
import csv
import statistics

TEXT_KINDS = {"char", "space", "back", "delword", "clear", "undo", "suggest"}
CORRECTIONS = {"back", "delword", "undo", "clear"}


def msd(a, b):
    """Minimum string distance (Levenshtein) between two strings."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def error_rate(target, typed):
    return msd(target, typed) / max(len(target), len(typed), 1)


def wpm(chars, seconds):
    if seconds <= 0 or chars < 2:
        return None
    return ((chars - 1) / 5.0) / (seconds / 60.0)


def _intervals(events, open_name, close_name, t_end, match=None):
    """Total seconds between open_name and the next close_name events."""
    total, start = 0.0, None
    for e in events:
        if e["event"] == open_name and start is None and (match is None or match(e)):
            start = e["t"]
        elif e["event"] == close_name and start is not None:
            total += e["t"] - start
            start = None
    if start is not None:
        total += max(t_end - start, 0.0)
    return total


def compute_metrics(events):
    """events: list of dicts ({'event': name, 't': seconds, ...}). Returns a nested dict."""
    events = [e for e in events if isinstance(e, dict) and "event" in e and "t" in e]
    if not events:
        return {"empty": True}
    t0, t_end = events[0]["t"], events[-1]["t"]
    header = next((e for e in events if e["event"] == "session_start"), {})
    mode = header.get("input_mode", "dwell")

    counts, sentences, study = {}, [], []
    cur = None
    phrase_uses = phrase_chars = repeats = abandoned = wasted_ks = 0
    picks = {"word": 0, "sentence": 0}
    sos = errors = scan_selects = voice_changes = 0
    mode_seconds, mode_since = {"dwell": 0.0, "scan": 0.0}, t0

    for e in events:
        name = e["event"]
        if name == "key":
            kind = str(e.get("action", "")).partition(":")[0]
            counts[kind] = counts.get(kind, 0) + 1
            if kind in TEXT_KINDS:
                if cur is None:
                    cur = {"t0": e["t"], "ks": 0, "corr": 0, "picks": 0}
                cur["ks"] += 1
                cur["corr"] += kind in CORRECTIONS
                cur["picks"] += kind == "suggest"
                if kind == "clear":                       # line abandoned: its key presses were wasted
                    abandoned += 1
                    wasted_ks += cur["ks"]
                    cur = None
        elif name == "speak":
            src, chars = e.get("source"), int(e.get("chars", 0))
            if src == "typed":
                if cur is not None and chars > 0:
                    secs = e["t"] - cur["t0"]
                    sentences.append({"chars": chars, "ks": cur["ks"], "corrections": cur["corr"],
                                      "picks": cur["picks"], "seconds": round(secs, 3), "wpm": wpm(chars, secs),
                                      "ksr": 1 - cur["ks"] / chars})
                cur = None
            elif src == "phrase":
                phrase_uses += 1
                phrase_chars += chars
            elif src == "repeat":
                repeats += 1
        elif name == "suggestion":
            picks[e.get("kind", "word")] = picks.get(e.get("kind", "word"), 0) + 1
        elif name == "sos":
            sos += 1
        elif name == "speech_error":
            errors += 1
        elif name == "scan_select":
            scan_selects += 1
        elif name == "voice":
            voice_changes += 1
        elif name == "input_mode":
            mode_seconds[mode] += e["t"] - mode_since
            mode, mode_since = e.get("mode", mode), e["t"]
        elif name == "study_item":
            study.append(e)
    mode_seconds[mode] += t_end - mode_since

    rest_s = _intervals(events, "rest", "wake", t_end)
    paused_s = _tracking_paused(events, t_end)
    duration = t_end - t0
    active = max(duration - rest_s, 0.0)

    n = len(sentences)
    chars = sum(s["chars"] for s in sentences)
    ks = sum(s["ks"] for s in sentences)
    secs = sum(s["seconds"] for s in sentences)
    corr = sum(s["corrections"] for s in sentences)
    wpms = [s["wpm"] for s in sentences if s["wpm"] is not None]

    raw = {"sentences": n, "chars": chars, "ks": ks, "seconds": secs, "corrections": corr,
           "study_items": len(study), "study_chars": sum(int(s.get("chars", 0)) for s in study),
           "study_msd": sum(int(s.get("msd", 0)) for s in study),
           "study_ks": sum(int(s.get("ks", 0)) for s in study),
           "study_seconds": sum(float(s.get("seconds", 0)) for s in study),
           "study_max_len": sum(int(s.get("denominator", s.get("chars", 0))) for s in study)}
    out = {
        "session": {"duration_s": round(duration, 1), "rest_s": round(rest_s, 1), "active_s": round(active, 1),
                    "gaze_paused_s": round(paused_s, 1),
                    "gaze_availability": round(1 - paused_s / active, 3) if active > 0 else None,
                    "mode_seconds": {k: round(v, 1) for k, v in mode_seconds.items()}},
        "typing": _typing_summary(raw, wpms),
        "usage": {"key_presses": dict(sorted(counts.items())), "quick_phrase_uses": phrase_uses,
                  "quick_phrase_chars": phrase_chars, "repeats": repeats, "suggestion_picks": picks,
                  "scan_selects": scan_selects, "abandoned_lines": abandoned, "wasted_key_presses": wasted_ks,
                  "sos_alarms": sos, "voice_changes": voice_changes, "speech_errors": errors},
        "study": _study_summary(raw, study),
        "sentences": sentences, "study_items": study, "raw": raw,
    }
    return out


def _tracking_paused(events, t_end):
    total, since = 0.0, None
    for e in events:
        if e["event"] != "tracking":
            continue
        if not e.get("enabled", True) and since is None:
            since = e["t"]
        elif e.get("enabled", True) and since is not None:
            total += e["t"] - since
            since = None
    if since is not None:
        total += max(t_end - since, 0.0)
    return total


def _typing_summary(raw, wpms):
    n, chars, ks, secs = raw["sentences"], raw["chars"], raw["ks"], raw["seconds"]
    if n == 0 or chars == 0:
        return {"sentences": 0}
    return {"sentences": n, "chars": chars, "key_presses": ks,
            "wpm": round(((chars - n) / 5.0) / (secs / 60.0), 2) if secs > 0 else None,
            "wpm_median": round(statistics.median(wpms), 2) if wpms else None,
            "kspc": round(ks / chars, 3), "ksr": round(1 - ks / chars, 3),
            "correction_rate": round(raw["corrections"] / ks, 3) if ks else 0.0}


def _study_summary(raw, items):
    n = raw["study_items"]
    if n == 0:
        return {"items": 0}
    chars, secs = raw["study_chars"], raw["study_seconds"]
    return {"items": n,
            "error_rate": round(raw["study_msd"] / max(raw["study_max_len"], 1), 4),
            "wpm": round(((chars - n) / 5.0) / (secs / 60.0), 2) if secs > 0 and chars > n else None,
            "kspc": round(raw["study_ks"] / chars, 3) if chars else None}


def aggregate(metrics_list):
    """Combine several sessions: sums the raw counters and recomputes the ratios."""
    raw = {}
    for m in metrics_list:
        for k, v in m.get("raw", {}).items():
            raw[k] = raw.get(k, 0) + v
    if not raw:
        return {"empty": True}
    wpms = [s["wpm"] for m in metrics_list for s in m.get("sentences", []) if s["wpm"] is not None]
    return {"sessions": len(metrics_list), "typing": _typing_summary(raw, wpms),
            "study": _study_summary(raw, [i for m in metrics_list for i in m.get("study_items", [])]),
            "raw": raw}


def format_summary(m):
    if m.get("empty"):
        return "No data."
    lines = []
    s = m.get("session")
    if s:
        lines.append(f"Session: {s['duration_s']} s total, {s['rest_s']} s resting, gaze paused {s['gaze_paused_s']} s"
                     + (f" (gaze available {s['gaze_availability'] * 100:.0f}% of active time)"
                        if s["gaze_availability"] is not None else "")
                     + f"; time in gaze mode {s['mode_seconds']['dwell']} s, scanning {s['mode_seconds']['scan']} s")
    if "sessions" in m:
        lines.append(f"Sessions combined: {m['sessions']}")
    t = m["typing"]
    if t.get("sentences"):
        lines.append(f"Typed sentences: {t['sentences']} ({t['chars']} characters, {t['key_presses']} key presses)")
        lines.append(f"  Speed: {t['wpm']} WPM (median sentence {t['wpm_median']})")
        lines.append(f"  Key presses per character: {t['kspc']}   keystrokes saved: {t['ksr'] * 100:.0f}%")
        lines.append(f"  Corrections: {t['correction_rate'] * 100:.0f}% of key presses")
    else:
        lines.append("Typed sentences: none yet")
    u = m.get("usage")
    if u:
        lines.append(f"Quick phrases: {u['quick_phrase_uses']} uses; suggestions picked: "
                     f"{u['suggestion_picks'].get('word', 0)} words, {u['suggestion_picks'].get('sentence', 0)} sentences; "
                     f"scan selections: {u['scan_selects']}; SOS alarms: {u['sos_alarms']}; speech errors: {u['speech_errors']}")
    st = m["study"]
    if st.get("items"):
        lines.append(f"Study: {st['items']} phrases, error rate {st['error_rate'] * 100:.1f}%, "
                     f"{st['wpm']} WPM, KSPC {st['kspc']}")
    return "\n".join(lines)


def export_csv(path, session_metrics):
    """session_metrics: list of (session_name, metrics). One row per typed sentence / study phrase."""
    cols = ["session", "type", "chars", "key_presses", "corrections", "suggestion_picks", "seconds", "wpm", "ksr",
            "msd", "error_rate"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for name, m in session_metrics:
            for s in m.get("sentences", []):
                w.writerow([name, "sentence", s["chars"], s["ks"], s["corrections"], s["picks"], s["seconds"],
                            "" if s["wpm"] is None else round(s["wpm"], 2), round(s["ksr"], 3), "", ""])
            for s in m.get("study_items", []):
                w.writerow([name, "study", s.get("chars", ""), s.get("ks", ""), "", "", s.get("seconds", ""),
                            s.get("wpm", ""), "", s.get("msd", ""), s.get("error_rate", "")])
