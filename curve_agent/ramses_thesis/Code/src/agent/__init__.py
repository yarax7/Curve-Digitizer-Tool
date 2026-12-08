"""The pipeline as one agent that uses a different skill for each step.

    skills/<name>/SKILL.md   what each step does, when to use it, how to judge its result
                             (the open Agent Skills format; also readable by other agents)
    tools.py                 the actions behind the skills, on a run folder (also a CLI)
    planner.py               which skills a goal needs: rules, or a local / API language model
    pipeline_agent.py        the agent loop: goal -> skills -> actions -> trace + dataset package

    python -m src.agent run my_papers\\ --prompt "yield strength of Ti-6Al-4V" --out runs/demo
"""
