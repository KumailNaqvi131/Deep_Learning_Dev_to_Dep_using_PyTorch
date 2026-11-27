"""
Run every chapter script one after another (a quick "does everything work?" check).

Usage:
    python run_all.py              # all chapters (~15 minutes on a GPU, much longer on a CPU)
    python run_all.py 3 4          # only chapters 3 and 4
    python run_all.py --list       # just list the scripts

Notes:
  * Chapters are run in order: Chapters 14-15 reuse the models trained in 12-13.
  * 02_flask_client.py needs a running server, so it is skipped; 01_flask_server.py is
    run with --selftest instead (it calls its own endpoint and exits).
  * Scripts that need an optional package (flask, onnx, ...) print a message and exit
    with code 0 when it is missing.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP = {"02_flask_client.py"}                        # needs a running server
EXTRA_ARGS = {"01_flask_server.py": ["--selftest"]}  # don't block on app.run()

args = [a for a in sys.argv[1:] if not a.startswith("--")]
chapters = sorted(ROOT.glob("Chapter_*"))
if args:
    chapters = [c for c in chapters if any(c.name.startswith(f"Chapter_{int(a):02d}") for a in args)]

scripts = [s for c in chapters for s in sorted(c.glob("[0-9][0-9]_*.py")) if s.name not in SKIP]
if "--list" in sys.argv:
    print("\n".join(str(s.relative_to(ROOT)) for s in scripts))
    raise SystemExit

results = []
for script in scripts:
    rel = script.relative_to(ROOT)
    print(f"\n{'=' * 70}\n>>> {rel}\n{'=' * 70}", flush=True)
    t0 = time.perf_counter()
    code = subprocess.call([sys.executable, script.name, *EXTRA_ARGS.get(script.name, [])],
                           cwd=script.parent)
    results.append((rel, code, time.perf_counter() - t0))

print(f"\n{'=' * 70}\nSUMMARY")
for rel, code, secs in results:
    print(f"  {'OK  ' if code == 0 else 'FAIL'} {secs:6.1f}s  {rel}")
failed = sum(code != 0 for _, code, _ in results)
print(f"\n{len(results) - failed}/{len(results)} scripts succeeded.")
sys.exit(1 if failed else 0)
