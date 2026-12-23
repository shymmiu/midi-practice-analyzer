"""Allow running the package via ``python -m midi_practice_analyzer``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
