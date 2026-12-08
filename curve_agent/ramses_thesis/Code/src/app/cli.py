"""Command-line interface: papers in, Excel + JSON out, with the agents' conversation visible.

Usage (from Code/):
    python -m src.app.cli run paper.pdf                          # one PDF
    python -m src.app.cli run papers_folder/ 2604.01452 -v       # a folder and an arXiv id, verbose
    python -m src.app.cli run 0709.0266 --definition battery_voltage_capacity --out runs/test
    python -m src.app.cli ask "mechanical properties of Mg-2Zn-1Mn" 2604.19939   # ask for specific data
    python -m src.app.cli ask "how stiff is it" paper.pdf --ask-llm local       # free local model for wording
    python -m src.app.cli review runs/test                       # what needs a human
    python -m src.app.cli definitions                            # available data definitions

Outputs in --out (default runs/<date-time>): dataset.xlsx, papers/<id>.json, run.json
"""
import argparse
import datetime
import os

from src.app import runner


def cmd_run(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    ids = runner.resolve_inputs(args.inputs)
    definition = runner.get_definition(args.definition)
    out = args.out or os.path.join(runner.RUNS_DIR, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    quiet = lambda s: print(s) if (args.verbose or not s.startswith("  [")) else None
    summary = runner.run_papers(ids, out, definition, args.llm, log=quiet, prompt=getattr(args, "prompt", None),
                                ask_llm=getattr(args, "ask_llm", None))
    c = summary["counts"]
    if os.path.abspath(os.path.dirname(out)) == os.path.abspath(runner.RUNS_DIR):
        # make terminal runs visible (and reviewable) in the web app too
        from src.common import paths
        paths.save_json(os.path.join(out, "status.json"), {
            "run_id": os.path.basename(out), "state": "done", "inputs": args.inputs, "papers": ids,
            "definition": definition["name"] if definition else None, "counts": c, "llm": args.llm,
            "created": summary["finished"], "finished": summary["finished"], "log": ["started from the terminal (cli)"]})
    print(f"\nDone: {c['papers']} paper(s), {c['figures']} curve figure(s), {c['series']} series, "
          f"{c['points']} points, {c['tables']} table(s), {c['review']} item(s) to review")
    if definition:
        print(f"Dataset '{definition['name']}': {c['dataset_rows']} rows from {c['dataset_series_used']} series "
              f"({c['dataset_series_not_used']} series not used; reasons in the 'Dataset - not used' sheet)")
    if summary.get("prompt"):
        print(f"Answer: {c.get('answer_rows', 0)} values ({c.get('answer_accept', 0)} accepted) in the 'Answer' sheet")
        if args.verbose or getattr(args, "show", False):
            ans = runner.paths.load_json(os.path.join(out, "answer.json"))
            for r in ans["rows"][:40]:
                print(f"  [{r['status']:6}] {r['paper']} {r['property']}: {r['value']:g} {r['unit'] or ''}"
                      f"  {r.get('sample') or ''}  ({r['source']}, {r['location']})")
    print(f"Excel: {os.path.join(out, 'dataset.xlsx')}")


def cmd_ask(args):
    args.definition, args.llm, args.show = None, False, True
    cmd_run(args)


def cmd_review(args):
    records = runner.load_records(args.run)
    n = 0
    for r in records:
        for f in r["figures"]:
            for s in f["series"]:
                if s["status"] != "accept":
                    n += 1
                    print(f"{r['paper']['id']}/{f['figure']} {s['series_id']} [{s['status']} {s['confidence']}] "
                          f"{s.get('name') or ''} {'; '.join(s.get('notes', []))}")
            if f.get("needs_review") and args.verbose:
                print(f"{r['paper']['id']}/{f['figure']} figure: {'; '.join(f.get('review_reasons', []))[:200]}")
    print(f"\n{n} series need review")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process papers")
    r.add_argument("inputs", nargs="+", help="PDF files, folders of PDFs, arXiv ids, or corpus paper ids")
    r.add_argument("--definition", help="data definition name (see `definitions`) or path to a JSON file")
    r.add_argument("--out", help="output folder")
    r.add_argument("--llm", action="store_true", help="let the optional Claude agent read legends the rules cannot")
    r.add_argument("-v", "--verbose", action="store_true", help="print every agent message")
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("ask", help="ask for specific data in words, e.g. \"mechanical properties of Ti-6Al-4V\"")
    a.add_argument("prompt", help="what to extract, in words")
    a.add_argument("inputs", nargs="+", help="PDF files, folders of PDFs, arXiv ids, or corpus paper ids")
    a.add_argument("--out", help="output folder")
    a.add_argument("--ask-llm", choices=["none", "local", "claude"], default="none",
                   help="language model for requests the rules cannot read (default none)")
    a.add_argument("-v", "--verbose", action="store_true")
    a.set_defaults(fn=cmd_ask)
    v = sub.add_parser("review", help="list what needs a human in a finished run")
    v.add_argument("run")
    v.add_argument("-v", "--verbose", action="store_true")
    v.set_defaults(fn=cmd_review)
    d = sub.add_parser("definitions", help="list data definitions")
    d.set_defaults(fn=lambda a: print("\n".join(runner.list_definitions())))
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
