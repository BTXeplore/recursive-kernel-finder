"""Module entry point for `python -m cerebellum`."""
import sys
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
