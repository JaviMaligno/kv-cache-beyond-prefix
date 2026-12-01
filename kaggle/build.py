"""Bundle the kvreuse package into a single Kaggle script.

    uv run python kaggle/build.py      # writes kaggle/kv-beyond-prefix/run.py

Kaggle has no access to this repo, so run.py carries the package sources as strings,
writes them under /kaggle/working/kvreuse_src at start-up and imports from there.
"""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "kvreuse"
OUT = ROOT / "kaggle" / "kv-beyond-prefix" / "run.py"
TEMPLATE = ROOT / "kaggle" / "run_template.py"


def main():
    files = {p.name: p.read_text() for p in sorted(SRC.glob("*.py"))}
    body = TEMPLATE.read_text()
    pkg = "PKG = {\n" + "".join(f"    {name!r}: {src!r},\n" for name, src in files.items()) + "}\n"
    out = body.replace("PKG = {}  # filled by kaggle/build.py\n", pkg)
    assert out != body, "placeholder not found"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out)
    compile(out, str(OUT), "exec")
    print(f"wrote {OUT} ({len(out) / 1024:.0f} KiB, {len(files)} modules: {', '.join(files)})")


if __name__ == "__main__":
    main()
