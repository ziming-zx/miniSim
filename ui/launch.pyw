"""Windows shortcut target. Keep startup failures visible without a console."""
import ctypes
import os
import sys
import traceback
from pathlib import Path

try:
    os.chdir(Path(__file__).resolve().parents[1])
    if sys.stdout is None:
        sys.stdout = sys.stderr = open(os.devnull, "w")
    from app import main
    main()
except Exception:
    ctypes.windll.user32.MessageBoxW(0, traceback.format_exc(), "miniSim startup error", 16)
