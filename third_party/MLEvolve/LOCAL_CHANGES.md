# Local Modifications

This directory is a modified version of the following upstream source:

- Repository: https://github.com/InternScience/MLEvolve
- Base commit: `f4a37b96c948bfed6564e62f3229e0b38e908d33`
- Copyright 2026 MLEvolve Team, Shanghai Artificial Intelligence Laboratory
- License: Apache License 2.0; see `LICENSE`. Original notices are retained.
- Paper: Du et al., *MLEvolve: A Self-Evolving Framework for Automated Machine
  Learning Algorithm Discovery*, arXiv:2606.06473 (2026).

Main course adaptations:

- `engine/agent_search.py`, `engine/execution.py`, and `llm/__init__.py`: explicit integration, trusted metrics and shared API transport.
- `engine/scheduler.py`: separate generation and execution scheduling; `engine/conditions.py` and `config/config.yaml`: course fusion, aggregation and resource settings.
- `agents/coldstart_families.py` and `agents/draft_agent.py`: proposed initial method families and branch assignment, with generic labels as fallback.
- Draft, debug, improve, review, coder and prompt modules: execution protocol, output formats, review and patch reliability.
- `agents/result_parse_agent.py`: structured-result compatibility and supervisor-measured scoring.

The prebuilt knowledge-base JSON files remain, but the course task identifier has no exact match and supplies no modeling guidance. Global Memory stays enabled. This is not an unchanged upstream release or an exact reproduction of every paper setting.

Outer sandboxing, pretrained-cache discovery and delivery are in `../../src/superagent/`. See the [modification notes](../../docs/changes-vs-paper.md) and [root README](../../README.md).
