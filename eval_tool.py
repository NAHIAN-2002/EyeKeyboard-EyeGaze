"""Look at the evaluation logs: speed (WPM), keystrokes saved, corrections, gaze availability, study error rate.

    python eval_tool.py list
    python eval_tool.py summary [session_file]        latest session by default
    python eval_tool.py summary --all                 all sessions combined
    python eval_tool.py export results.csv [--all]    one row per typed sentence / study phrase
    python eval_tool.py delete --all --yes            delete every log
    python eval_tool.py prune --days 30               delete logs older than N days

Logs live in data/logs/ and contain timings and counts only (not what was typed) unless the keyboard was
started with --log-text.
"""
import argparse
import sys
import time
from pathlib import Path

from evaluation import (LOG_DIR, aggregate, compute_metrics, export_csv, format_summary, list_sessions,
                        load_events)


def _targets(args):
    files = list_sessions(args.dir)
    if getattr(args, "file", None):
        return [Path(args.file)]
    if getattr(args, "all", False):
        return files
    return files[-1:]


def cmd_list(args):
    files = list_sessions(args.dir)
    if not files:
        print("No sessions logged yet.")
        return 0
    for f in files:
        m = compute_metrics(load_events(f))
        t = m.get("typing", {}) if not m.get("empty") else {}
        dur = m["session"]["duration_s"] if not m.get("empty") else 0
        print(f"{f.name}  {dur:>7.0f} s  sentences: {t.get('sentences', 0)}")
    return 0


def cmd_summary(args):
    files = _targets(args)
    if not files:
        print("No sessions logged yet.")
        return 1
    metrics = [compute_metrics(load_events(f)) for f in files]
    if len(metrics) == 1:
        print(files[0].name)
        print(format_summary(metrics[0]))
    else:
        print(format_summary(aggregate([m for m in metrics if not m.get("empty")])))
    return 0


def cmd_export(args):
    files = _targets(args)
    if not files:
        print("No sessions logged yet.")
        return 1
    export_csv(args.out, [(f.name, compute_metrics(load_events(f))) for f in files])
    print(f"Wrote {args.out} ({len(files)} session(s)).")
    return 0


def cmd_delete(args):
    files = list_sessions(args.dir)
    if not args.all or not files:
        print("Nothing to delete (use --all)." if not args.all else "No sessions logged yet.")
        return 1
    if not args.yes:
        try:
            ok = input(f"Delete {len(files)} log file(s)? Type YES to confirm: ").strip() == "YES"
        except EOFError:
            ok = False
        if not ok:
            print("Cancelled.")
            return 1
    for f in files:
        f.unlink()
    print(f"Deleted {len(files)} log file(s).")
    return 0


def cmd_prune(args):
    limit = time.time() - args.days * 86400
    n = 0
    for f in list_sessions(args.dir):
        if f.stat().st_mtime < limit:
            f.unlink()
            n += 1
    print(f"Deleted {n} log file(s) older than {args.days} days.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(LOG_DIR), help="log folder (default data/logs)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    s = sub.add_parser("summary"); s.add_argument("file", nargs="?"); s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_summary)
    s = sub.add_parser("export"); s.add_argument("out"); s.add_argument("file", nargs="?")
    s.add_argument("--all", action="store_true"); s.set_defaults(fn=cmd_export)
    s = sub.add_parser("delete"); s.add_argument("--all", action="store_true"); s.add_argument("--yes", action="store_true")
    s.set_defaults(fn=cmd_delete)
    s = sub.add_parser("prune"); s.add_argument("--days", type=float, required=True); s.set_defaults(fn=cmd_prune)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
