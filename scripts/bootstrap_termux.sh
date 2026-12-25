#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

pkg update -y
pkg install -y python python-numpy git
python -c 'import numpy; print("NumPy", numpy.__version__)'
python scripts/diagnose.py
