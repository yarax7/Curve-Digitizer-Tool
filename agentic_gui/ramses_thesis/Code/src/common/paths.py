"""Every path in the project is anchored here, so scripts work from any working directory."""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")
PDFS = os.path.join(DATA, "pdfs")
FIGURES = os.path.join(DATA, "figures")
ANNOTATED = os.path.join(DATA, "annotated")
STEP2_OUT = os.path.join(DATA, "step2_output")
GROUND_TRUTH = os.path.join(DATA, "ground_truth")
MANIFEST = os.path.join(DATA, "corpus_manifest.json")
SOURCE = os.path.join(DATA, "source")            # arXiv LaTeX source per paper
STEP3_OUT = os.path.join(DATA, "step3_output")    # extracted data series
SYNTH = os.path.join(DATA, "synthetic")           # generated stress-test plots with exact truth

FIGURE_CLASSES = ("curves", "images", "diagrams")


def paper_ids():
    """Ids of every PDF in data/pdfs (the filename without .pdf)."""
    if not os.path.isdir(PDFS):
        return []
    return sorted(f[:-4] for f in os.listdir(PDFS) if f.lower().endswith(".pdf"))


def pdf_path(paper_id):
    return os.path.join(PDFS, f"{paper_id}.pdf")


def figures_dir(paper_id):
    return os.path.join(FIGURES, paper_id)


def annotated_dir(paper_id):
    return os.path.join(ANNOTATED, paper_id)


def step2_dir(paper_id):
    return os.path.join(STEP2_OUT, paper_id)


def ground_truth_dir(paper_id):
    return os.path.join(GROUND_TRUTH, paper_id)


def source_dir(paper_id):
    return os.path.join(SOURCE, paper_id)


def step3_dir(paper_id):
    return os.path.join(STEP3_OUT, paper_id)


def find_figures(paper_id, classes=FIGURE_CLASSES):
    """(class_name, path) for every figure PNG of a paper in the given class folders."""
    found = []
    for cls in classes:
        d = os.path.join(figures_dir(paper_id), cls)
        if os.path.isdir(d):
            found += [(cls, os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".png")]
    return found


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
