import sys

# Import ImageMagick before PyTorch loads its own JPEG/OpenMP libraries.
if "--dry-run" not in sys.argv and "--help" not in sys.argv:
    from wand.api import library as _wand  # noqa: F401

from plato.evaluation.runner import main

if __name__ == "__main__":
    main("libero")
