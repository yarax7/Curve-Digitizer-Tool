"""Offline dataset generation: local PDFs in, dataset package out, with no network access at all.

    check     are all models available locally? (exit code 1 if not)
    prefetch  download every model once, while online (then `check` passes)
    bundle    copy the models into one folder, to move the tool to a computer without internet
    build     run the whole pipeline on local PDFs with the network blocked; writes the dataset
              package described in docs/dataset_format.md

Usage (from Code/):
    python -m src.app.offline check
    python -m src.app.offline prefetch
    python -m src.app.offline build my_pdfs\\ --out datasets\\batch1 [--definition stress_strain]
                                    [--prompt "yield strength of Ti-6Al-4V"] [--ask-llm local]
    python -m src.app.offline bundle --out D:\\figure2data_offline
    python -m src.app.offline build my_pdfs\\ --out out --cache D:\\figure2data_offline\\hf_cache

In `build`, every connection to another computer raises an error, so a run that finishes is proof
that nothing was downloaded or sent. Papers are given as PDF files or folders; arXiv ids are refused.
"""
import argparse
import os
import shutil
import socket
import sys

# models the pipeline loads (Hugging Face repo ids); "optional" ones are only for Ask --ask-llm local
REQUIRED = {
    "vikp/surya_layout3": "Step 1 figure detection (layout)",
    "vikp/surya_det3": "Step 1/2 text detection",
    "vikp/surya_rec2": "Step 2 OCR (tick labels, legends)",
    "openai/clip-vit-base-patch32": "Step 1 figure classifier",
}
OPTIONAL = {"Qwen/Qwen2.5-1.5B-Instruct": "Ask: local language model for requests (--ask-llm local)"}
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}


class OfflineError(RuntimeError):
    pass


def go_offline(cache=None):
    """Must run before huggingface_hub / transformers are imported."""
    if cache:
        os.environ["HF_HUB_CACHE"] = os.path.abspath(cache if os.path.basename(cache) == "hub"
                                                     else os.path.join(cache, "hub"))
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    def blocked(host):
        raise OfflineError(f"offline mode: blocked a network connection to {host}")

    orig_connect, orig_gai = socket.socket.connect, socket.getaddrinfo

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOCAL_HOSTS:
            blocked(host)
        return orig_connect(self, address)

    def getaddrinfo(host, *a, **k):
        if host not in LOCAL_HOSTS and host is not None:
            blocked(host)
        return orig_gai(host, *a, **k)

    socket.socket.connect = connect
    socket.getaddrinfo = getaddrinfo


def _cached(repo):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return None


def _size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


def check(verbose=True):
    """{name: (ok, detail)} for every required local asset."""
    from src.curve_model import infer
    out = {}
    for repo, what in {**REQUIRED, **OPTIONAL}.items():
        p = _cached(repo)
        out[repo] = (p is not None, what, f"{_size(p):.0f} MB" if p else "missing", repo in OPTIONAL)
    p = infer.model_path()
    out["curve model"] = (os.path.exists(p), "Step 3 learned curve extraction (tier C_model)",
                          os.path.relpath(p) if os.path.exists(p) else f"missing ({p}); rule-based tracing is used instead",
                          True)
    if verbose:
        for name, (ok, what, detail, optional) in out.items():
            mark = "ok     " if ok else ("absent " if optional else "MISSING")
            print(f"  [{mark}] {name:32} {what}  ({detail})")
    return out


def cmd_check(a):
    go_offline(a.cache)
    res = check()
    missing = [k for k, (ok, _, _, opt) in res.items() if not ok and not opt]
    print("\nready for offline use" if not missing else
          f"\nnot ready: {len(missing)} required model(s) missing; run `python -m src.app.offline prefetch` while online")
    return 1 if missing else 0


def cmd_prefetch(a):
    from huggingface_hub import snapshot_download

    from src.common.net import use_system_certs
    use_system_certs()
    repos = list(REQUIRED) + (list(OPTIONAL) if a.with_optional else [])
    for repo in repos:
        print(f"downloading {repo} ...")
        snapshot_download(repo)
    print("done; now run `python -m src.app.offline check`")
    return 0


def cmd_bundle(a):
    from huggingface_hub import constants

    from src.common import paths
    from src.curve_model import infer
    out = os.path.abspath(a.out)
    hub = os.path.join(out, "hf_cache", "hub")
    os.makedirs(hub, exist_ok=True)
    repos = list(REQUIRED) + (list(OPTIONAL) if a.with_optional else [])
    for repo in repos:
        folder = "models--" + repo.replace("/", "--")
        src = os.path.join(constants.HF_HUB_CACHE, folder)
        if not os.path.isdir(src):
            print(f"  {repo}: not in the local cache (run prefetch first)")
            return 1
        print(f"  copying {repo} ({_size(src):.0f} MB)")
        shutil.copytree(src, os.path.join(hub, folder), dirs_exist_ok=True)
    if infer.available():
        os.makedirs(os.path.join(out, "models"), exist_ok=True)
        for ext in (".pt", ".json"):
            p = infer.model_path()[:-3] + ext
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, "models", os.path.basename(p)))
    with open(os.path.join(out, "README_OFFLINE.txt"), "w", encoding="utf-8") as f:
        f.write(BUNDLE_README.format(code=paths.ROOT))
    print(f"bundle written to {out} ({_size(out):.0f} MB); see README_OFFLINE.txt")
    return 0


BUNDLE_README = """Offline bundle for the figure-to-data pipeline
================================================

Contents
  hf_cache/   the pretrained models (figure detection, OCR, figure classifier)
  models/     the trained curve model (copy into Code/models/ on the target computer)

On the computer without internet
  1. Copy the project's Code folder (without .venv) and this bundle.
  2. Install Python 3.13 and the packages. On a computer WITH internet, run
         pip download -r requirements.txt -d wheels
     copy the wheels folder over, then on the target computer:
         python -m venv .venv
         .venv\\Scripts\\pip install --no-index --find-links wheels -r requirements.txt
  3. Copy models\\curvenet.pt (and .json) into Code\\models\\.
  4. Check:   python -m src.app.offline check --cache <this folder>\\hf_cache
  5. Run:     python -m src.app.offline build <folder of PDFs> --out <output folder> --cache <this folder>\\hf_cache

The source computer's code folder was: {code}
"""


def cmd_build(a):
    go_offline(a.cache)
    from src.app import runner
    res = check(verbose=False)
    missing = [k for k, (ok, _, _, opt) in res.items() if not ok and not opt]
    if missing:
        print("missing models: " + ", ".join(missing) + "\nrun `python -m src.app.offline check` for details")
        return 1
    if a.ask_llm == "local" and not res["Qwen/Qwen2.5-1.5B-Instruct"][0]:
        print("--ask-llm local needs the local language model: run `prefetch --with-optional` while online")
        return 1
    for item in a.inputs:
        if runner.ARXIV_ID.match(item) and not os.path.exists(item):
            print(f"{item}: arXiv ids need the internet; give PDF files or folders in offline mode")
            return 1
    ids = runner.resolve_inputs(a.inputs)
    if not ids:
        print("no PDFs found in the inputs")
        return 1
    definition = runner.get_definition(a.definition)
    print(f"offline build: {len(ids)} paper(s), network blocked, curve model "
          f"{'on' if res['curve model'][0] else 'off (rule-based tracing)'}")
    quiet = lambda s: print(s) if (a.verbose or not s.startswith("  [")) else None
    summary = runner.run_papers(ids, a.out, definition, False, log=quiet, prompt=a.prompt,
                                ask_llm=a.ask_llm, offline=True)
    c = summary["counts"]
    print(f"\nDataset package in {os.path.abspath(a.out)}: {c['papers']} paper(s), {c['series']} series, "
          f"{c['points']} points (Excel), {c['review']} item(s) to review; format: docs/dataset_format.md")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="are all models available locally?")
    c.add_argument("--cache", help="model cache folder (from `bundle`); default: this computer's cache")
    c.set_defaults(fn=cmd_check)
    f = sub.add_parser("prefetch", help="download every model once (needs internet)")
    f.add_argument("--with-optional", action="store_true", help="also the local language model for Ask (3 GB)")
    f.set_defaults(fn=cmd_prefetch)
    b = sub.add_parser("bundle", help="copy the models into one folder for another computer")
    b.add_argument("--out", required=True)
    b.add_argument("--with-optional", action="store_true")
    b.set_defaults(fn=cmd_bundle)
    r = sub.add_parser("build", help="local PDFs -> dataset package, network blocked")
    r.add_argument("inputs", nargs="+", help="PDF files or folders of PDFs")
    r.add_argument("--out", required=True, help="output folder for the dataset package")
    r.add_argument("--definition", help="data definition name or JSON file")
    r.add_argument("--prompt", help="what to extract, in words (Ask)")
    r.add_argument("--ask-llm", choices=["none", "local"], default="none")
    r.add_argument("--cache", help="model cache folder (from `bundle`)")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=cmd_build)
    a = p.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
