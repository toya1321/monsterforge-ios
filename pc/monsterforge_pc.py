"""MonsterForge PC launcher (ComfyUI's embedded Python). MonsterForge.exe runs it with --window."""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
window = "--window" in sys.argv
if window or sys.stdout is None:
    log = open(os.path.join(ROOT, "monsterforge.log"), "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log
try:
    import numpy, scipy, PIL  # noqa: F401
except ImportError as e:
    print("必要な部品がありません:", e, "\ninstall.bat をもう一度実行してください")
    if not window:
        input()
    sys.exit(1)
_missing = []
for _mod, _pkg in (("skimage", "scikit-image"), ("onnxruntime", "onnxruntime")):   # smooth legs / body-part recognition
    try:
        __import__(_mod)
    except ImportError:
        _missing.append(_pkg)
if _missing:
    import subprocess, threading
    # install quietly in the background; until then those steps fall back to the simpler methods
    threading.Thread(target=lambda: subprocess.run([sys.executable, "-s", "-m", "pip", "install", "-q", *_missing],
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)), daemon=True).start()
from app.server import main

if __name__ == "__main__":
    main(window=True)
