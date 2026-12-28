"""The README must not point at pictures that are missing."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_every_image_in_the_readme_exists() -> None:
    images = re.findall(r"!\[[^\]]*\]\((docs/images/[^)]+)\)", README)
    assert images, "the README should show screenshots"
    missing = [name for name in images if not (ROOT / name).is_file()]
    assert not missing, f"missing image files: {missing}"


def test_readme_has_the_ci_badge() -> None:
    assert "actions/workflows/ci.yml/badge.svg" in README
