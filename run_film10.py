"""FiLM10 task, queue and analysis command line; importing it creates no run files."""
import sys
from pathlib import Path

# Existing registry modules import `layers` from forecasting_task. Bind both real
# source roots so a clean unpacked delivery also works without an inherited PYTHONPATH.
_root=Path(__file__).resolve().parent
for _path in (_root/'forecasting_task',_root):
    sys.path.insert(0,str(_path))

from film10.cli import main

if __name__=='__main__': main()
