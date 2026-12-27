# Depends on: __future__, scry.cli.
# Provides: Module entry point for `python -m scry`.
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
