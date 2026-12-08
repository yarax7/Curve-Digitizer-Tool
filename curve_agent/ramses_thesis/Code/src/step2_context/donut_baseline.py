"""Baseline for Step 2: ask Donut DocVQA the same questions and store answers in the Step 2 schema.

Only labels are covered (no ticks, steps or legend swatches), so this is scored on the fields
it can produce. Output goes to data/step2_output_donut/ so the same scorer can compare methods:
    python -m src.step2_context.donut_baseline --paper 2202.13945
    python -m src.evaluation.score_step2 --pred-root data/step2_output_donut --name donut

Also usable on one figure with a free-form question:
    python -m src.step2_context.donut_baseline --figure data/figures/<paper>/curves/<fig>.png --question "What is plotted on the x axis?"
"""
import argparse
import os

from PIL import Image

from src.common import paths
from src.common.net import use_system_certs

MODEL_ID = "naver-clova-ix/donut-base-finetuned-docvqa"
OUT_ROOT = os.path.join(paths.DATA, "step2_output_donut")
QUESTIONS = {
    "title": "What is the title of the chart?",
    "x_label": "What is the label of the x axis?",
    "y_label": "What is the label of the y axis?",
    "legend": "What are the names in the legend?",
}


def load_donut():
    import torch
    from transformers import DonutProcessor, VisionEncoderDecoderModel
    use_system_certs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Donut DocVQA on {device.upper()}...")
    processor = DonutProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(device)
    return processor, model, device


def ask(image, question, processor, model, device):
    import torch
    prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    decoder_input_ids = processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=model.decoder.config.max_position_embeddings,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )
    seq = processor.batch_decode(outputs.sequences)[0]
    seq = seq.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    try:
        return seq.split("<s_answer>")[1].split("</s_answer>")[0].strip()
    except IndexError:
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--figure", help="single figure PNG (prints the answer to --question)")
    parser.add_argument("--question", default="What is the caption or title of this figure?")
    args = parser.parse_args()

    processor, model, device = load_donut()

    if args.figure:
        print(f"Q: {args.question}\nA: {ask(Image.open(args.figure).convert('RGB'), args.question, processor, model, device)}")
        return

    ids = paths.paper_ids() if args.all else (args.paper or [])
    if not ids:
        parser.error("give --all, --paper or --figure")
    for pid in ids:
        for _, fig in paths.find_figures(pid, classes=["curves"]):
            stem = os.path.splitext(os.path.basename(fig))[0]
            img = Image.open(fig).convert("RGB")
            ans = {k: ask(img, q, processor, model, device) for k, q in QUESTIONS.items()}
            legend = [s.strip() for s in ans["legend"].replace(";", ",").split(",") if s.strip()]
            paths.save_json(os.path.join(OUT_ROOT, pid, f"{stem}.json"), {
                "figure": f"{pid}/{stem}",
                "panels": [{"title": ans["title"] or None,
                            "x": {"label": ans["x_label"] or None},
                            "y": {"label": ans["y_label"] or None}}],
                "legend": {"present": bool(legend), "entries": [{"text": t} for t in legend]},
                "_raw_answers": ans,
            })
            print(f"{pid}/{stem}: {ans}")


if __name__ == "__main__":
    main()
