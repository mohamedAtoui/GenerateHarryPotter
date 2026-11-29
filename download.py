"""Download Project Gutenberg ebook 11, keeping source and checksum metadata."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/7f18748e114b994d5d9454d5793581bc0b9cf9d7/11-0.txt"


def main():
    with urlopen(URL, timeout=60) as response:
        raw = response.read()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    # Keep the downloaded license separately; train on the book body alone.
    start = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", text)
    end = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError("Unexpected source markers; inspect the source before training")
    body = text[start.end() : end.start()].strip() + "\n"
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    (folder / "alice.txt").write_text(body)
    (folder / "gutenberg-original.txt").write_bytes(raw)
    (folder / "alice.metadata.json").write_text(
        json.dumps(
            {
                "title": "Alice's Adventures in Wonderland",
                "author": "Lewis Carroll",
                "source": URL,
                "catalog": "https://www.gutenberg.org/ebooks/11",
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
                "characters": len(body),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {len(body):,} characters to data/alice.txt")


if __name__ == "__main__":
    main()
