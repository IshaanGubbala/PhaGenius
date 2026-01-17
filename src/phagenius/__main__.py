"""
Entry point for running PhaGenius as a module.

Usage:
    python -m phagenius <command> [options]

Examples:
    python -m phagenius download all
    python -m phagenius pipeline run
    python -m phagenius qc run
"""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
