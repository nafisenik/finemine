cd /mnt/nikeghbal/gga
# scripts/queue.py shadowed the standard library's `queue` module, which torch imports, so
# every run launched after it landed died instantly with
#   ImportError: cannot import name 'Queue' from 'queue'
# Renamed, and the directory checked for any other stdlib collision.
[ -f scripts/queue.py ] && mv scripts/queue.py scripts/queue_status.py
rm -f scripts/__pycache__/queue.cpython*.pyc
python3 - <<'PYTHON'
import sys
from pathlib import Path
stdlib = set(sys.stdlib_module_names)
clashes = sorted(p.name for p in Path("scripts").glob("*.py") if p.stem in stdlib)
print("stdlib name clashes in scripts/:", clashes or "none")
PYTHON
python3 -c "import queue, torch; print('queue/torch import ok')"
