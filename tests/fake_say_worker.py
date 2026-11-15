"""Stand-in for speech/say_worker.py used by the tests (same protocol, scripted behaviour)."""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--speak-seconds", type=float, default=0.2)
ap.add_argument("--fail", action="store_true")
ap.add_argument("--no-ready", action="store_true")
ap.add_argument("--startup-error", action="store_true")
ap.add_argument("--log")
args = ap.parse_args()
for s in (sys.stdin, sys.stdout):
    s.reconfigure(encoding="utf-8")
if args.startup_error:
    print(json.dumps({"error": "RuntimeError: no engine"}), flush=True)
    sys.exit(2)
if args.no_ready:
    time.sleep(30)
print("READY", flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg["cmd"] == "voices":
        print(json.dumps({"voices": [{"id": "v1", "name": "Voice One", "lang": "en"},
                                     {"id": "v2", "name": "Microsoft Zira Desktop - English (United States)", "lang": ""}]}),
              flush=True)
    elif msg["cmd"] == "speak":
        if args.log:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"pid": os.getpid(), **msg}, ensure_ascii=False) + "\n")
        if args.fail:
            print(json.dumps({"error": "RuntimeError: voice exploded"}), flush=True)
            sys.exit(3)
        time.sleep(args.speak_seconds)
        print("DONE", flush=True)
        sys.exit(0)
    elif msg["cmd"] == "quit":
        sys.exit(0)
