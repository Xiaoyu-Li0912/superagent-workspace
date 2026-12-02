# Upstream Attribution and Modifications

## Source

- Repository: [InternScience/MLEvolve](https://github.com/InternScience/MLEvolve).
- Upstream commit: `f4a37b96c948bfed6564e62f3229e0b38e908d33`.
- Paper: Du et al., *MLEvolve: A Self-Evolving Framework for Automated Machine Learning Algorithm Discovery*, arXiv:2606.06473 (2026).
- Copyright: Copyright 2026 MLEvolve Team, Shanghai Artificial Intelligence Laboratory.
- License: [Apache License 2.0](../third_party/MLEvolve/LICENSE). Original license and copyright notices are retained.

This project develops a course-specific system from that implementation. The report describes the submitted implementation rather than claiming an unchanged upstream release or an exact reproduction of every paper setting.

## Responsibilities

`third_party/MLEvolve/` implements progressive MCGS/UCT search, draft generation, debugging and improvement, stepwise and diff-based code generation, branch evolution, fusion, aggregation and global memory. `src/superagent/` implements course data conversion, the execution protocol, API transport, resource limits, independent scoring, freezing and inference. The outer layer also supplies stopping limits, trusted metrics and a noise floor for the stagnation threshold.

## Main Changes

| Area | Adaptation |
| --- | --- |
| Execution and scoring | Unified `train`/`predict` interface, persisted model artifacts, normalized predictions, supervisor-held validation labels and independently measured scores. |
| API and accounting | Explicit transport through a shared gateway; request/response, model, token and ledger records; budget/time stopping signals. |
| Scheduling | Separate generation and candidate execution queues; independent execution pool; tracking of in-flight work and processing of results during shutdown. |
| Initial branches | Runtime LLM proposals of method families, assigned across drafts; generic labels as fallback rather than task-specific prebuilt guidance. |
| Fusion and aggregation | Time/budget progress windows, stagnation checks, late-stage opportunities and separate aggregation decisions in the course search version. |
| Generation reliability | Course prompts, parsing schemas, executability review and diff-patch syntax regression guards. |
| Sandbox | Institution-approved Singularity backend in addition to Linux bubblewrap, retaining network isolation, minimal mounts and resource limits. |
| Pretrained tools | Read-only offline Hugging Face cache; available encoders and model-card paths exposed to the agent for autonomous selection. |
| Delivery | Frozen selected solution, fresh-process reload, one-time final evaluation and API-free prediction. |

## Knowledge and Memory

The upstream `engine/coldstart/*.json` files remain. The adapter fixes `exp_id` to `course_classification`, which is absent from the task mapping. Exact lookup returns no models and `None model` guidance, and the draft generator skips that guidance block. The selected runs preserve the configuration and `coldstart_guidance_found: false` records.

Global Memory still records and retrieves experience generated during search using BGE. Runtime method-family proposals also remain active. A previously explored supervisor-side external code-search component is not part of this version.

## Submitted Version

Runtime code comes from the formal HPC `superagent-agent` working tree, based on team commit `7f486f70d005cd9f61caed993e0b108fd93e9aa4` plus its pre-experiment deployment changes. Source status and patches are retained in `logs/`. The separate searchfix experiment is not included. This final pass translates and organizes the submission materials without changing search, scoring, selected models or historical experiment records.
