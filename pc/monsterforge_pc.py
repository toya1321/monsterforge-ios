"""MonsterForge PC launcher (run with ComfyUI's embedded Python: start.bat)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import numpy, scipy, PIL  # noqa: F401
except ImportError as e:
    print("必要な部品がありません:", e, "\ninstall.bat をもう一度実行してください")
    input(); sys.exit(1)
from app.server import main

if __name__ == "__main__":
    main()
