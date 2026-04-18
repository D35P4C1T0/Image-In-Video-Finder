from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
MARKER_START = "<!-- README_UI_PREVIEW_START -->"
MARKER_END = "<!-- README_UI_PREVIEW_END -->"
PREVIEW_BLOCK = """<!-- README_UI_PREVIEW_START -->
## UI Preview

![Image In Video Finder UI](docs/readme/ui-preview.png)
<!-- README_UI_PREVIEW_END -->"""


def main() -> int:
    readme = README_PATH.read_text(encoding="utf-8")

    if MARKER_START in readme and MARKER_END in readme:
        start = readme.index(MARKER_START)
        end = readme.index(MARKER_END) + len(MARKER_END)
        updated = readme[:start] + PREVIEW_BLOCK + readme[end:]
    else:
        parts = readme.split("\n", 4)
        if len(parts) >= 5 and parts[0].startswith("# "):
            updated = "\n".join(parts[:4]) + "\n\n" + PREVIEW_BLOCK + "\n\n" + parts[4]
        else:
            updated = PREVIEW_BLOCK + "\n\n" + readme

    if updated != readme:
        README_PATH.write_text(updated, encoding="utf-8")

    print(README_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

