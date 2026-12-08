"""Build the corpus: find arXiv papers and download their PDFs.

Searching uses the `arxiv` package (paging, retries and the 3-second delay arXiv asks for).
Every paper is recorded in data/corpus_manifest.json, so the corpus is reproducible.

Two ways to add papers:
  * topic queries aimed at figure-rich engineering curves (QUERIES below)
  * the newest papers of an arXiv category, e.g. materials science

Usage (from Code/):
    python -m src.corpus.fetch_papers --per-query 2
    python -m src.corpus.fetch_papers --recent cond-mat.mtrl-sci --max 40
    python -m src.corpus.fetch_papers --ids 2604.01452 2509.06917
    python -m src.corpus.fetch_papers --recent cond-mat.mtrl-sci --max 5 --dry-run
    python -m src.corpus.fetch_papers --query 'abs:"yield strength" AND abs:alloy' --max 15 --field test-mech
"""
import argparse
import datetime
import os
import time
import urllib.request

import arxiv

from src.common import paths
from src.common.net import use_system_certs

DELAY_SECONDS = 3  # arXiv asks API clients to wait between requests
MIN_PDF_BYTES = 100_000

# (field, arXiv search query). Aimed at papers with complex, multi-series engineering curves.
QUERIES = [
    ("materials", 'abs:"stress-strain curve" AND cat:cond-mat.mtrl-sci'),
    ("materials", 'abs:"hysteresis loop" AND cat:cond-mat.mtrl-sci'),
    ("mechanical", 'abs:"fatigue" AND abs:"S-N curve"'),
    ("corrosion", 'abs:"polarization curve" AND abs:"corrosion"'),
    ("electrical", 'abs:"impedance spectroscopy" AND abs:"Nyquist" AND abs:"measured"'),
    ("energy", 'abs:"charge-discharge curves" AND abs:"battery"'),
    ("civil", 'abs:"load-displacement curve" AND abs:"concrete"'),
    ("spectroscopy", 'abs:"X-ray diffraction" AND abs:"patterns" AND cat:cond-mat.mtrl-sci'),
]

SAMPLE = {
    "id": "2202.13945",
    "title": "Sample paper: X-ray defect detection (original test document)",
    "field": "ndt",
    "query": "manual",
}


def client():
    use_system_certs()      # `arxiv` uses requests/certifi, which this network's TLS proxy breaks
    return arxiv.Client(page_size=100, delay_seconds=DELAY_SECONDS, num_retries=5)


def _record(r, field, query):
    short = r.get_short_id()                      # e.g. 2604.01452v2 -> 2604.01452
    return {
        "id": short.rsplit("v", 1)[0] if short.rsplit("v", 1)[-1].isdigit() else short,
        "title": " ".join(r.title.split()),
        "published": r.published.date().isoformat(),
        "primary_category": r.primary_category,
        "field": field,
        "query": query,
        "pdf_url": r.pdf_url,
    }


def download_pdf(paper_id, dest, url=None):
    req = urllib.request.Request(url or f"https://arxiv.org/pdf/{paper_id}",
                                 headers={"User-Agent": "thesis-corpus-fetcher"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF") or len(data) < MIN_PDF_BYTES:
        raise ValueError(f"not a usable PDF ({len(data)} bytes)")
    with open(dest, "wb") as f:
        f.write(data)


def candidates(args):
    """(field, query, iterator of arxiv.Result) per source requested on the command line."""
    c = client()
    if args.ids:
        yield "manual", "ids", c.results(arxiv.Search(id_list=args.ids, max_results=len(args.ids)))
    if args.recent:
        q = f"cat:{args.recent}"
        # newest first; ask for extra because some will already be in the corpus
        yield f"{args.recent}-recent", q, c.results(arxiv.Search(
            query=q, max_results=args.max * 3, sort_by=arxiv.SortCriterion.SubmittedDate))
    if args.query:
        yield args.field, args.query, c.results(arxiv.Search(query=args.query, max_results=args.max * 4))
    if not (args.ids or args.recent or args.query):
        for field, q in QUERIES:
            yield field, q, c.results(arxiv.Search(query=q, max_results=args.per_query * 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-query", type=int, default=2, help="papers per topic query (default mode)")
    parser.add_argument("--recent", help="arXiv category, e.g. cond-mat.mtrl-sci: newest papers")
    parser.add_argument("--max", type=int, default=40, help="papers to take with --recent")
    parser.add_argument("--ids", nargs="+", help="specific arXiv ids")
    parser.add_argument("--query", help="an arXiv search query; takes --max papers")
    parser.add_argument("--field", default="query", help="field name recorded for --query papers")
    parser.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    args = parser.parse_args()

    os.makedirs(paths.PDFS, exist_ok=True)
    manifest = paths.load_json(paths.MANIFEST, default=[])
    known = {m["id"] for m in manifest}
    if SAMPLE["id"] not in known and os.path.exists(paths.pdf_path(SAMPLE["id"])):
        manifest.append({**SAMPLE, "published": None, "downloaded": None})
        known.add(SAMPLE["id"])

    for field, query, results in candidates(args):
        limit = args.max if (args.recent and field.endswith("-recent")) or query == args.query else (
            len(args.ids) if field == "manual" else args.per_query)
        taken = 0
        try:
            for r in results:
                if taken >= limit:
                    break
                rec = _record(r, field, query)
                if rec["id"] in known:
                    continue
                print(f"[{field}] {rec['id']}  {rec['title'][:80]}")
                if args.dry_run:
                    taken += 1
                    continue
                time.sleep(DELAY_SECONDS)
                try:
                    download_pdf(rec["id"], paths.pdf_path(rec["id"]), rec["pdf_url"])
                except Exception as e:
                    print(f"    download failed: {e}")
                    continue
                rec["downloaded"] = datetime.date.today().isoformat()
                manifest.append(rec)
                known.add(rec["id"])
                taken += 1
                paths.save_json(paths.MANIFEST, manifest)
        except Exception as e:                 # one failed source must not stop the others
            print(f"[{field}] search failed: {type(e).__name__}: {e}")
    paths.save_json(paths.MANIFEST, manifest)
    print(f"\nCorpus: {len(manifest)} paper(s) in {paths.MANIFEST}")


if __name__ == "__main__":
    main()
