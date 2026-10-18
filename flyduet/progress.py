"""Project log in docs/PROGRESS.md.

Sections are keyed, so rerunning a notebook cell replaces its section instead
of appending duplicates.
"""
import datetime as _dt
import re

from . import paths

HEADER = """# Sinek Duet - progress log

Read this file first at the start of every session.
"""


def set_section(key, title, lines):
    """Create or replace the section `key`. `lines` is a str or list of markdown lines."""
    p = paths.DOCS / "PROGRESS.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    text = p.read_text() if p.exists() else HEADER
    if isinstance(lines, str):
        lines = [lines]
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    body = "\n".join(l if l.startswith(("-", "|", "#", " ")) or not l else f"- {l}" for l in lines)
    block = f"<!-- {key} -->\n## {title} (updated {stamp})\n{body}\n<!-- /{key} -->\n"
    pat = re.compile(rf"<!-- {re.escape(key)} -->.*?<!-- /{re.escape(key)} -->\n", re.S)
    text = pat.sub(lambda m: block, text) if pat.search(text) else text.rstrip("\n") + "\n\n" + block
    p.write_text(text)


def package_versions(names=("numpy", "pandas", "pyarrow", "torch", "scipy")):
    from importlib.metadata import version, PackageNotFoundError
    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out
