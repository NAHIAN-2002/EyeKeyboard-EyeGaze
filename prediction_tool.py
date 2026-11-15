"""Manage the personal word/sentence suggestions (stored only on this computer: data/personal_model.json).

    python prediction_tool.py stats
    python prediction_tool.py train messages.txt [--age-days 30]   learn from past messages (one per line)
    python prediction_tool.py forget blorf                         remove a word + sentences containing it, for good
    python prediction_tool.py unblock blorf                        allow a forgotten word again
    python prediction_tool.py reset [--yes]                        delete everything that was learned
    python prediction_tool.py simulate                             estimate keystrokes saved on sample sentences

Only learn from text you wrote yourself (or have permission to use). Numbers, e-mail addresses, links and
password-like text are skipped automatically.
"""
import argparse
import sys
import time
from pathlib import Path

from prediction import MODEL_FILE, PersonalSuggester, simulate_typing

SAMPLE = ["I need some water.", "Please turn on the light.", "Can you call my daughter?",
          "I am feeling tired today.", "Thank you for helping me.", "I would like some tea.",
          "Please close the window.", "I want to watch television.", "Can you adjust my pillow?",
          "I need to use the bathroom."]


def cmd_stats(m, args):
    st = m.stats(top=args.top)
    print(f"Words: {st['words']}  bigrams: {st['bigrams']}  trigrams: {st['trigrams']}  sentences: {st['sentences']}")
    print("Top words:     ", ", ".join(f"{w} ({v})" for w, v in st["top_words"]) or "-")
    print("Top sentences: ", "; ".join(f"{s} ({v})" for s, v in st["top_sentences"]) or "-")
    print("Forgotten:     ", ", ".join(st["blocked"]) or "-")
    return 0


def cmd_train(m, args):
    path = Path(args.file)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        print("Cannot read file:", e)
        return 1
    when = time.time() - args.age_days * 86400
    m.autosave = False
    n = 0
    for line in lines:
        if line.strip():
            m.learn(line, now=when)
            n += 1
    m.save()
    print(f"Learned from {n} lines. Words known: {m.stats()['words']}, sentences: {m.stats()['sentences']}")
    return 0


def cmd_forget(m, args):
    n = m.forget(args.term)
    print(f"Forgot '{args.term}' ({n} entries removed). It will not be suggested or learned again.")
    return 0


def cmd_unblock(m, args):
    m.unblock(args.term)
    print(f"'{args.term}' can be learned again.")
    return 0


def cmd_reset(m, args):
    if not args.yes:
        try:
            ok = input("Delete everything the keyboard has learned? Type YES to confirm: ").strip() == "YES"
        except EOFError:
            ok = False
        if not ok:
            print("Cancelled.")
            return 1
    m.reset()
    print("All learned data deleted.")
    return 0


def cmd_simulate(m, args):
    trial = PersonalSuggester(prior=m.prior, autosave=False)          # fresh model: your own data is not touched
    for rnd in (1, 2, 3):
        r = simulate_typing(trial, SAMPLE)
        print(f"Round {rnd}: {r['keystrokes']} selections for {r['chars']} characters "
              f"({r['saved_ratio'] * 100:.0f}% saved)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL_FILE), help="model file (default: data/personal_model.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats"); s.add_argument("--top", type=int, default=10); s.set_defaults(fn=cmd_stats)
    s = sub.add_parser("train"); s.add_argument("file"); s.add_argument("--age-days", type=float, default=0.0)
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("forget"); s.add_argument("term"); s.set_defaults(fn=cmd_forget)
    s = sub.add_parser("unblock"); s.add_argument("term"); s.set_defaults(fn=cmd_unblock)
    s = sub.add_parser("reset"); s.add_argument("--yes", action="store_true"); s.set_defaults(fn=cmd_reset)
    sub.add_parser("simulate").set_defaults(fn=cmd_simulate)
    args = ap.parse_args(argv)
    return args.fn(PersonalSuggester(args.model), args)


if __name__ == "__main__":
    sys.exit(main())
