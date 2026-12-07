"""Stage the public documentation and resolve links to repository sources."""

import argparse
from pathlib import Path
import os
import re
from tempfile import NamedTemporaryFile
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "src"
STAGE = ROOT / "docs" / "build" / "docs-source"
REPOSITORY = "https://github.com/dssgabriel/iai/blob/main/"
DESIGN_PAGES = (
    "iai/architecture.md",
    "iai/execution.md",
    "iai/accelerator-offload.md",
    "iai/md-map/exploration.md",
    "iai/stencil/api-proposal.md",
    "iai/tuning/engine.md",
)

def stage_file(target, content):
    if target.is_file() and target.read_bytes() == content:
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep temporary files outside the watched tree and publish each update atomically.
    with NamedTemporaryFile(dir=STAGE.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(content)
            pending.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def stage_docs():
    pages = {}
    for path in DOCS.rglob("*"):
        if not path.is_file() or path.name in {"requirements.in", "requirements.txt"}:
            continue
        source = path.relative_to(ROOT)
        destination = path.relative_to(DOCS)
        if destination == Path("README.md"):
            destination = Path("index.md")
        pages[source] = destination

    for name in DESIGN_PAGES:
        source = Path("design") / name
        pages[source] = source

    for source, destination in pages.items():
        target = STAGE / destination
        if source.suffix != ".md":
            stage_file(target, (ROOT / source).read_bytes())
            continue

        def rewrite_link(match):
            link = match.group(1)
            path, separator, fragment = link.partition("#")
            if not path or ":" in path or path.startswith("/"):
                return match.group(0)
            linked_source = Path(os.path.normpath(source.parent / path))
            if linked_source in pages:
                url = os.path.relpath(pages[linked_source], destination.parent)
            else:
                url = REPOSITORY + linked_source.as_posix()
            return f"]({url}{separator}{fragment})"

        content = (ROOT / source).read_text(encoding="utf-8")
        rewritten = re.sub(r"\]\(([^\s()]+)\)", rewrite_link, content)
        stage_file(target, rewritten.encode("utf-8"))

    destinations = set(pages.values())
    for target in STAGE.rglob("*"):
        if target.is_file() and target.relative_to(STAGE) not in destinations:
            target.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Restage on source edits until interrupted")
    args = parser.parse_args()
    stage_docs()

    if args.watch:
        print("Watching documentation sources. Press Ctrl+C to stop.", flush=True)
        try:
            while True:
                sleep(0.5)
                try:
                    stage_docs()
                except FileNotFoundError:
                    # An editor may briefly remove a source while replacing it.
                    continue
        except KeyboardInterrupt:
            pass
