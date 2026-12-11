"""Run from a source checkout on Windows, Linux, or Colab."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from kws.cli import entrypoint

if __name__ == '__main__':
    entrypoint()
