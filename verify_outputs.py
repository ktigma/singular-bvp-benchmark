"""Regenerate in a clean directory. Compare LaTeX, PNG pixels and rendered PDFs."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parent


def render(file):
    with pymupdf.open(file) as doc:
        if len(doc) != 1:
            raise ValueError(file)
        pix = doc[0].get_pixmap(dpi=300)
        return pix.width, pix.height, pix.samples


def pixels(file):
    with Image.open(file) as image:
        return image.size, image.convert("RGBA").tobytes()


def main():
    errors = []
    with TemporaryDirectory() as work:
        dest = Path(work)
        subprocess.run([sys.executable, ROOT / "reproduce.py", "--out", dest], check=True)
        for folder, ext, count, read in [
            ("tables", "tex", 7, Path.read_bytes),
            ("figures", "png", 6, pixels),
            ("figures", "pdf", 6, render),
        ]:
            expected = sorted(f.name for f in (ROOT / folder).glob("*." + ext))
            actual = sorted(f.name for f in (dest / folder).glob("*." + ext))
            if len(expected) != count or actual != expected:
                raise ValueError(f"Unexpected {ext} inventory: {expected} vs {actual}")
            for name in expected:
                if read(ROOT / folder / name) != read(dest / folder / name):
                    errors.append(name)
                else:
                    print("OK", name)
    if errors:
        sys.exit("Different outputs: " + ", ".join(errors))
    print("Verified 7 table bodies, 6 PNG previews and 6 PDF figures at 300 dpi.")


if __name__ == "__main__":
    main()
