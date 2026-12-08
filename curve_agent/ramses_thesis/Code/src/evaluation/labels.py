"""Reference labels for the pipeline statistics: one JSON file per task in data/labels/.

    data/labels/<task>.json = {"task": ..., "items": {item_id: {"label": ..., "source": "model"|"human",
                                                              "model_label": ..., "note": ..., "updated": ...}}}

Every label says who made it. Provisional labels made by an AI model looking at contact sheets (not by
the pipeline) are marked "model"; a person confirming or fixing one in the web app (/labels) makes it
"human" and keeps the original as "model_label", so the report can measure how often the two agree.

Tasks and item ids
    detection        <paper>/p<page>                 {"boxes": [[x0,y0,x1,y1], ...]}  page fractions
    classification   <paper>/<figure>                "curves" | "images" | "diagrams"
    axes             <paper>/<figure>/<panel>/<x|y>  {"ok": bool, "why": str}
    curves           <paper>/<figure>                {"n_curves": int, "names": {series_id: "right"|"wrong"|"missing"}}
    units            <paper>/<figure>/<series>/<x|y> {"unit": str|None}   the unit printed on the axis
    conditions       c<k>                            {"text": str, "expected": [{"name","value","unit"}]}
    tables           <paper>/p<page>/<i>             {"real": bool}
    datasets         <definition>/<paper>/<figure>/<series>   {"fits": bool}
    prompts          q<k>                            {"prompt": str, "expected": {...}}
    ask              <paper>                         {"values": [{"material","property","value","unit"}]}
    micrographs      <paper>/<figure>                {"scale_nm": float, "bar_px": float|None}

Splits (to expose overfitting): dev = the 15 papers the rules were developed on; new = the 40
papers added on 6 Oct (seen only while fixing bugs); test = papers fetched on 16 Oct and never used
for tuning (manifest field "test-mech").
"""
import datetime
import os

from src.common import paths

LABELS = os.path.join(paths.DATA, "labels")
SHEETS = os.path.join(LABELS, "sheets")


def _path(task):
    return os.path.join(LABELS, f"{task}.json")


def load(task):
    return paths.load_json(_path(task), default={"task": task, "items": {}})


def items(task):
    return load(task)["items"]


def put(task, item_id, label, source="model", note=None, store=None):
    """Set one label. A human label keeps the earlier model label for the agreement statistic."""
    data = store if store is not None else load(task)
    old = data["items"].get(item_id)
    rec = {"label": label, "source": source, "note": note,
           "updated": datetime.datetime.now().isoformat(timespec="seconds")}
    if source == "human" and old:
        rec["model_label"] = old.get("model_label", old["label"] if old.get("source") == "model" else None)
    data["items"][item_id] = rec
    if store is None:
        paths.save_json(_path(task), data)
    return rec


def put_many(task, labels, source="model"):
    """labels: {item_id: label}. Existing human labels are never overwritten by model labels."""
    data = load(task)
    for k, v in labels.items():
        if source == "model" and data["items"].get(k, {}).get("source") == "human":
            continue
        put(task, k, v, source, store=data)
    paths.save_json(_path(task), data)
    return len(labels)


_SPLITS = None


def split_of(paper_id):
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = {}
        for m in paths.load_json(paths.MANIFEST, default=[]):
            f = m.get("field") or ""
            _SPLITS[m["id"]] = "test" if f.startswith("test") else ("new" if f.endswith("-recent") else "dev")
    return _SPLITS.get(paper_id, "dev")


def papers(split):
    return [p for p in paths.paper_ids() if split_of(p) == split]
