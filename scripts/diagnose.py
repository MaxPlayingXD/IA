from __future__ import annotations

import os
import platform
import shutil
import sys


def main():
    print("=== DIAGNÓSTICO ARIELITOIA ===")
    print("Sistema:", platform.platform())
    print("Arquitectura:", platform.machine())
    print("Python:", sys.version.split()[0])
    try:
        import numpy as np
        print("NumPy:", np.__version__)
    except Exception as exc:
        print("NumPy: NO DISPONIBLE —", exc)
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        print("RAM total estimada:", round(page_size * pages / (1024 ** 3), 2), "GiB")
    except (ValueError, OSError, AttributeError):
        print("RAM total: no disponible")
    usage = shutil.disk_usage(os.path.expanduser("~"))
    print("Espacio libre:", round(usage.free / (1024 ** 3), 2), "GiB")
    print("Nota: Android puede cerrar procesos por temperatura o presión de memoria.")


if __name__ == "__main__":
    main()
