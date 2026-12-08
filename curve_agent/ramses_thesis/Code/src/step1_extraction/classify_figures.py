"""Step 1b: zero-shot routing of extracted figures into class folders with CLIP.

Usage (from Code/):
    python -m src.step1_extraction.classify_figures --all
    python -m src.step1_extraction.classify_figures --paper 2202.13945
"""
import argparse
import os

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.common import paths

# Each class maps to the folder it is routed into and to one or more CLIP text prompts.
# To add a class, add an entry here (and its name to paths.FIGURE_CLASSES).
# Prompts of the same class are averaged into one score.
CLASSES = {
    "curves": [
        "a plot, line chart, or curve graph with numeric axes and coordinates",
    ],
    "images": [
        "a photograph, microscopy image, X-ray scan, or specimen picture",
    ],
    "diagrams": [
        "a flowchart or block diagram with boxes, arrows and text labels",
        "a schematic, workflow, or architecture diagram",
    ],
}

MODEL_NAME = "openai/clip-vit-base-patch32"


def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Zero-Shot Classifier (CLIP) on {device.upper()}...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    return model, processor, device


def collect_figures(fig_dir):
    """PNGs at the top of fig_dir (freshly extracted) plus those already in class folders.
    A fresh crop supersedes a same-named one in a class folder."""
    found = {}
    for cls in paths.FIGURE_CLASSES:
        d = os.path.join(fig_dir, cls)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".png"):
                    found[f] = os.path.join(d, f)
    for f in sorted(os.listdir(fig_dir)):
        p = os.path.join(fig_dir, f)
        if f.endswith(".png") and os.path.isfile(p):
            found[f] = p
    return found


def classify_paper(paper_id, model, processor, device):
    fig_dir = paths.figures_dir(paper_id)
    if not os.path.isdir(fig_dir):
        print(f"{paper_id}: no figures directory, run extract_figures first.")
        return

    class_names = list(CLASSES)
    for c in class_names:
        os.makedirs(os.path.join(fig_dir, c), exist_ok=True)

    # Flatten every prompt, remembering which class each belongs to
    prompts, prompt_class = [], []
    for idx, name in enumerate(class_names):
        for p in CLASSES[name]:
            prompts.append(p)
            prompt_class.append(idx)
    prompt_class = torch.tensor(prompt_class, device=device)

    files = collect_figures(fig_dir)
    records = paths.load_json(os.path.join(fig_dir, "figures.json"), default=[])
    by_file = {r["file"]: r for r in records}
    print(f"\n=== {paper_id}: {len(files)} figures ===")

    for filename, file_path in files.items():
        image = Image.open(file_path).convert("RGB")
        inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0]  # one similarity score per prompt
            # Average prompts within a class, then softmax across classes
            class_logits = torch.stack([logits[prompt_class == i].mean() for i in range(len(class_names))])
            probs = class_logits.softmax(dim=0).cpu().numpy()

        best = int(probs.argmax())
        classification, confidence = class_names[best], float(probs[best])
        dest_path = os.path.join(fig_dir, classification, filename)

        if os.path.abspath(file_path) != os.path.abspath(dest_path):
            os.replace(file_path, dest_path)
        # Remove stale copies of this figure left in other class folders
        for c in class_names:
            stale = os.path.join(fig_dir, c, filename)
            if c != classification and os.path.exists(stale):
                os.remove(stale)

        if filename in by_file:
            by_file[filename]["class"] = classification
            by_file[filename]["class_confidence"] = round(confidence, 4)
            by_file[filename]["class_scores"] = {n: round(float(p), 4) for n, p in zip(class_names, probs)}

        scores = ", ".join(f"{n} {p*100:.1f}%" for n, p in zip(class_names, probs))
        print(f"  [{classification.upper()} {confidence*100:.1f}%] {filename}   ({scores})")

    if records:
        paths.save_json(os.path.join(fig_dir, "figures.json"), records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append", help="paper id; repeatable")
    parser.add_argument("--all", action="store_true", help="classify every paper that has extracted figures")
    args = parser.parse_args()

    ids = paths.paper_ids() if args.all else (args.paper or [])
    ids = [i for i in ids if os.path.isdir(paths.figures_dir(i))] if args.all else ids
    if not ids:
        parser.error("give --all or at least one --paper")

    model, processor, device = load_clip()
    for paper_id in ids:
        classify_paper(paper_id, model, processor, device)
    print("\nClassification complete!")


if __name__ == "__main__":
    main()
