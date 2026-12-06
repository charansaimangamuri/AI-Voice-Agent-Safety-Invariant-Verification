"""Cross-platform zero-setup one-command execution script."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_audit.cli import main  # noqa: E402


if __name__ == "__main__":
    args = sys.argv[1:] if len(sys.argv) > 1 else ["run", "--calls", "10000", "--workers", "1"]
    sys.exit(main(args))
