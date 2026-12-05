"""Stage the public documentation and resolve links to repository sources."""

from pathlib import Path
import os
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
STAGE = ROOT / "build" / "docs-source"
REPOSITORY = "https://github.com/dssgabriel/iai/blob/main/"
DESIGN_PAGES = (
    "computational_model.md",
    "architecture.md",
    "execution.md",
    "accelerator-offload.md",
    "md-map/exploration.md",
    "stencil/api-proposal.md",
    "tuning/engine.md",
)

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
    source = Path("design/iai") / name
    pages[source] = source

if STAGE.exists():
    shutil.rmtree(STAGE)

for source, destination in pages.items():
    target = STAGE / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix != ".md":
        shutil.copyfile(ROOT / source, target)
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
    target.write_text(re.sub(r"\]\(([^\s()]+)\)", rewrite_link, content), encoding="utf-8")
