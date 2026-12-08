"""Tier B input: download each paper's arXiv LaTeX source and index its figures.

For every paper in data/pdfs: fetch https://arxiv.org/e-print/<id>, detect what came back
(tarball, single gzipped .tex, or the PDF itself when no source exists), unpack into
data/source/<id>/, and write data/source/<id>/figures_index.json listing every figure
environment with its number, caption, label and included files.

Usage (from Code/):
    python -m src.corpus.fetch_source --all
    python -m src.corpus.fetch_source --paper 1305.2876
"""
import argparse
import datetime
import gzip
import io
import os
import re
import tarfile
import time
import urllib.request

from src.common import paths

DELAY_SECONDS = 3
GRAPHICS_EXT = [".pdf", ".eps", ".ps", ".png", ".jpg", ".jpeg"]


def download(pid):
    req = urllib.request.Request(f"https://arxiv.org/e-print/{pid}", headers={"User-Agent": "thesis-corpus-fetcher"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def unpack(data, dest):
    """Returns 'tar', 'tex' or 'none' (arXiv returned the PDF: the authors submitted no source)."""
    os.makedirs(dest, exist_ok=True)
    if data[:4] == b"%PDF":
        return "none"
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(dest, filter="data")
        return "tar"
    except tarfile.TarError:
        pass
    try:
        text = gzip.decompress(data)
    except OSError:
        text = data
    with open(os.path.join(dest, "main.tex"), "wb") as f:
        f.write(text)
    return "tex"


# ---------------------------------------------------------------- LaTeX figure index

def _strip_comments(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def _balanced(s, start):
    """Content of the {...} group starting at s[start] == '{'."""
    depth, i = 0, start
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i]
        i += 1
    return s[start + 1:]


def _command_arg(s, cmd):
    m = re.search(r"\\" + cmd + r"\*?\s*(\[[^\]]*\])?\s*\{", s)
    return _balanced(s, m.end() - 1) if m else None


def plain_caption(tex):
    """Readable caption text: LaTeX commands dropped, their text kept, math kept loosely."""
    if not tex:
        return ""
    t = re.sub(r"\\(label|ref|cite\w*|eqref)\s*\{[^}]*\}", "", tex)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}$~\\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _all_tex(src_dir):
    """Main .tex text with \\input/\\include files inlined (so figure numbering follows the document)."""
    texs = []
    for root, _, files in os.walk(src_dir):
        texs += [os.path.join(root, f) for f in files if f.endswith(".tex")]
    main = next((t for t in texs if "\\documentclass" in open(t, encoding="utf-8", errors="ignore").read()), None)
    if main is None:
        return "\n".join(open(t, encoding="utf-8", errors="ignore").read() for t in texs)

    def inline(path, depth=0):
        text = _strip_comments(open(path, encoding="utf-8", errors="ignore").read())
        if depth > 5:
            return text

        def repl(m):
            name = m.group(2).strip()
            for cand in (name, name + ".tex"):
                p = os.path.join(os.path.dirname(main), cand)
                if os.path.exists(p):
                    return inline(p, depth + 1)
            return ""
        return re.sub(r"\\(input|include)\s*\{([^}]*)\}", repl, text)
    return inline(main)


def _resolve(src_dir, name, graphicspath):
    name = name.strip()
    bases = [src_dir] + [os.path.join(src_dir, g) for g in graphicspath]
    for b in bases:
        for ext in [""] + GRAPHICS_EXT:
            p = os.path.normpath(os.path.join(b, name + ext))
            if os.path.isfile(p):
                return os.path.relpath(p, src_dir).replace("\\", "/")
    return None


def index_figures(src_dir):
    tex = _all_tex(src_dir)
    gp = re.findall(r"\\graphicspath\s*\{((?:\{[^}]*\})+)\}", tex)
    graphicspath = re.findall(r"\{([^}]*)\}", gp[0]) if gp else []
    figures, number = [], 0
    for m in re.finditer(r"\\begin\{(figure\*?|SCfigure\*?|wrapfigure)\}(.*?)\\end\{\1\}", tex, re.S):
        body = m.group(2)
        number += 1
        includes = []
        for g in re.finditer(r"\\includegraphics\*?\s*(\[[^\]]*\])?\s*\{([^}]*)\}", body):
            includes.append({"name": g.group(2), "file": _resolve(src_dir, g.group(2), graphicspath)})
        # the figure's own caption/label: ignore those inside sub-figures (often empty "\caption{}")
        top = re.sub(r"\\begin\{subfigure\*?\}.*?\\end\{subfigure\*?\}", " ", body, flags=re.S)
        top = re.sub(r"\\subfloat\s*(\[[^\]]*\])?", " ", top)
        figures.append({
            "number": number,
            "label": (_command_arg(top, "label") or "").strip() or None,
            "caption": plain_caption(_command_arg(top, "caption")),
            "includes": includes,
        })
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true", help="download again even if already present")
    args = parser.parse_args()
    ids = paths.paper_ids() if args.all else (args.paper or [])
    if not ids:
        parser.error("give --all or --paper")

    manifest = paths.load_json(paths.MANIFEST, default=[])
    by_id = {m["id"]: m for m in manifest}
    for n, pid in enumerate(ids):
        dest = paths.source_dir(pid)
        idx_path = os.path.join(dest, "figures_index.json")
        if os.path.exists(idx_path) and not args.force:
            kind = by_id.get(pid, {}).get("source", "?")
        else:
            if n:
                time.sleep(DELAY_SECONDS)
            try:
                kind = unpack(download(pid), dest)
            except Exception as e:
                print(f"{pid}: download failed: {e}")
                continue
            figs = index_figures(dest) if kind != "none" else []
            paths.save_json(idx_path, figs)
        figs = paths.load_json(idx_path, default=[])
        n_inc = sum(len(f["includes"]) for f in figs)
        n_res = sum(1 for f in figs for i in f["includes"] if i["file"])
        print(f"{pid:12} source={kind:4}  figure envs={len(figs):3}  includes={n_inc:3}  resolved={n_res:3}")
        if pid in by_id:
            by_id[pid]["source"] = kind
            by_id[pid]["source_fetched"] = datetime.date.today().isoformat()
    paths.save_json(paths.MANIFEST, manifest)


if __name__ == "__main__":
    main()
