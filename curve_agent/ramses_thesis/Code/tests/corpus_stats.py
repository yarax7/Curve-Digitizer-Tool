"""Statistics of a finished run, for the weekly report (and a dataset workbook per definition).

python -m tests.corpus_stats runs/corpus_2026-10-06
"""
import collections
import os
import sys

from src.app import runner
from src.dataset.build import build
from src.dataset.export import write_excel


def main(run_dir):
    recs = runner.load_records(run_dir)
    st, tier, kinds = collections.Counter(), collections.Counter(), collections.Counter()
    agent, unit_axes, cond_series, named = collections.Counter(), collections.Counter(), 0, 0
    n_series = 0
    for r in recs:
        for f in r["figures"]:
            tier[f.get("tier") or "none"] += 1
            for m in f.get("trace", []):
                agent[m["kind"]] += 1
                note = m.get("note", "")
                if "adopted stricter" in note:
                    agent["retry adopted"] += 1
                if "kept the first trace" in note:
                    agent["retry refused"] += 1
                if "agrees with the vector" in note:
                    agent["cross-check agreed"] += 1
                if "disagrees" in note or "could not trace" in note:
                    agent["cross-check failed"] += 1
                if note.startswith("units found in caption"):
                    agent["unit found in caption"] += 1
            for s in f["series"]:
                n_series += 1
                st[s["status"]] += 1
                kinds[s["kind"]] += 1
                named += bool(s.get("name"))
                cond_series += bool(s["conditions"])
                for ax in ("x", "y"):
                    a = s.get(ax) or {}
                    unit_axes["with unit" if a.get("unit") else ("label only" if a.get("label") else "nothing")] += 1
    print("figures by method:", dict(tier))
    print("series:", n_series, "status:", dict(st), "kinds:", dict(kinds))
    print(f"named from legend: {named}  with >=1 condition: {cond_series}")
    print("axes:", dict(unit_axes))
    print("agent messages/actions:", {k: v for k, v in agent.items()})
    tabs = collections.Counter(t["status"] for r in recs for t in r.get("tables", []))
    print("tables:", dict(tabs))
    os.makedirs(os.path.join(run_dir, "datasets"), exist_ok=True)
    for name in runner.list_definitions():
        d = runner.get_definition(name)
        ds = build(recs, d)
        papers = {r["paper"] for r in ds["rows"]}
        print(f"definition {name}: {len(ds['rows'])} rows, {ds['n_series_used']} series, {len(papers)} paper(s): {sorted(papers)}")
        write_excel(recs, os.path.join(run_dir, "datasets", f"{name}.xlsx"), ds)


if __name__ == "__main__":
    main(sys.argv[1])
