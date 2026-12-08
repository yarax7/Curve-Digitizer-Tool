"""The pipeline agent from the terminal.

    python -m src.agent run <pdfs|folder|arXiv ids> --out runs/demo [--prompt "..."] [--definition NAME]
                            [--planner rules|local|claude] [--offline]
    python -m src.agent skills                     # the skills the agent can use
    python -m src.agent install --target claude-code [--dest <folder>]   # copy the skills for another agent
"""
import argparse
import datetime
import os
import shutil
import sys

from src.agent.skills import SKILLS_DIR, load_skills
from src.common import paths

TARGETS = {
    # folder (relative to the project root Tesis/) where each agent looks for project skills
    "claude-code": os.path.join("..", ".claude", "skills"),
    "codex": os.path.join("..", ".agents", "skills"),
}


def cmd_run(a):
    if a.offline:
        from src.app.offline import go_offline
        go_offline(a.cache)
    from src.app import runner
    out = a.out or os.path.join(runner.RUNS_DIR, "agent_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    definition = runner.get_definition(a.definition)
    quiet = (lambda s: print(s)) if a.verbose else (lambda s: print(s) if s.startswith("[") else None)
    s = runner.run_papers(a.inputs, out, definition, a.llm, log=quiet, prompt=a.prompt, ask_llm=a.ask_llm,
                          offline=a.offline, planner=a.planner)
    print(f"\nskills used: {', '.join(f'{k} x{v}' for k, v in s['skills_used'].items())}")
    c = s["counts"]
    print(f"dataset package in {os.path.abspath(out)}: {c.get('series', 0)} series, {c.get('points', 0)} points; "
          f"step-by-step log: agent_log.md")
    return 0


def cmd_skills(a):
    for name, s in load_skills().items():
        print(f"[step {s.step:>2}] {name:22} tools: {', '.join(s.tools):20} {'(optional)' if s.optional else ''}")
        print(f"           {s.description}\n")
    return 0


def cmd_install(a):
    dest = os.path.abspath(a.dest or os.path.join(paths.ROOT, TARGETS[a.target]))
    os.makedirs(dest, exist_ok=True)
    for name in load_skills():
        shutil.copytree(os.path.join(SKILLS_DIR, name), os.path.join(dest, name), dirs_exist_ok=True)
    print(f"{len(load_skills())} skills copied to {dest}\nRun the agent from {os.path.dirname(paths.ROOT)} "
          f"and its tools from Code/ (python -m src.agent.tools ...).")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline agent on papers")
    r.add_argument("inputs", nargs="+")
    r.add_argument("--out")
    r.add_argument("--prompt", help="what to extract, in words")
    r.add_argument("--definition", help="data definition name or JSON file")
    r.add_argument("--planner", default="rules", choices=["rules", "local", "claude"],
                   help="who chooses the skills (default rules; local = free local model)")
    r.add_argument("--ask-llm", choices=["none", "local", "claude"], default="none")
    r.add_argument("--llm", action="store_true", help="optional LLM agent for legends (needs Claude)")
    r.add_argument("--offline", action="store_true", help="block the network (models must be on this computer)")
    r.add_argument("--cache", help="model cache folder from `python -m src.app.offline bundle`")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("skills", help="list the skills")
    s.set_defaults(fn=cmd_skills)
    i = sub.add_parser("install", help="copy the skills where another agent finds them")
    i.add_argument("--target", choices=sorted(TARGETS), default="claude-code")
    i.add_argument("--dest", help="custom folder")
    i.set_defaults(fn=cmd_install)
    a = p.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
