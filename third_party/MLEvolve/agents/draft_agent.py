# Modified for AIAA3102 course integration; see MLEvolve/LOCAL_CHANGES.md.
"""Draft Agent: initial plan and code draft."""

import logging
import time
from pathlib import Path
from typing import Any, Optional

from llm import compile_prompt_to_md, generate
from engine.search_node import SearchNode
from agents.coder import plan_and_code_query, stepwise_plan_and_code_query
from agents.coldstart_families import (
    family_directive,
    _current_branch_index,
    _parallel_draft_count,
)
from agents import coldstart_families
from agents.triggers import register_node
from agents.prompts import (
    ROBUSTNESS_GENERALIZATION_STRATEGY,
    prompt_leakage_prevention,
    prompt_resp_fmt,
    get_prompt_environment,
    get_impl_guideline_from_agent,
)
from agents.planner import build_chat_prompt_for_model

logger = logging.getLogger("MLEvolve")


def _implementation_references(agent, family):
    """Retrieval moment #2 of exactly two: first concrete algorithm per branch.

    Moment #1 (in `_families_for_run`) looks up each family at the CONCEPT level,
    while the run is still deciding what to explore. This one happens only when a
    branch is about to turn its assigned family into actual code, so the query is
    implementation-oriented ("how is this built in sklearn/torch") rather than
    conceptual. It runs once per branch and never again — no in-loop refresh, no
    per-step re-query.

    Returns a prompt-ready block or "".
    """
    if not family:
        return ""
    integration = getattr(agent, "integration", None)
    lookup = getattr(integration, "method_research_family", None) if integration else None
    if lookup is None:
        return ""
    terms = family.get("search_terms") or ""
    try:
        return lookup(family["name"], f"{terms} python implementation") or ""
    except TypeError:
        try:
            return lookup(family["name"]) or ""
        except Exception:
            return ""
    except Exception:
        return ""


def _families_for_run(agent, parallel, branch_index):
    """Propose families ONCE per run, then hand each branch its own.

    Retrieval happens here (moment #1 of exactly two): once per run the model
    proposes the method families, and every proposed family is looked up
    unconditionally. The result is cached on the agent, so the second and third
    parallel drafts reuse it instead of searching again — retrieval must not
    become a per-branch cost.

    Family assignment uses a claim table, not just the branch counter: parallel
    drafts are generated before any of them registers, so several can observe the
    same branch count. Without claiming, every branch got family #0 (observed in
    the 2026-11-27 16:12 smoke).
    """
    if parallel <= 1:
        return [], None

    cached = getattr(agent, "_coldstart_families", None)
    if cached is None:
        def generate_fn(prompt):
            return generate(
                prompt=prompt,
                temperature=agent.acfg.code.temp,
                cfg=agent.cfg,
            )

        integration = getattr(agent, "integration", None)
        research_fn = None
        if integration is not None and hasattr(integration, "method_research_family"):
            research_fn = integration.method_research_family

        cached = coldstart_families.propose_families(
            agent, parallel, generate_fn, research_fn)
        agent._coldstart_families = cached
        agent._coldstart_claimed = set()
        logger.info(
            f"[coldstart] families for this run: {[f['name'] for f in cached]}"
        )

    if not cached:
        return [], None

    claimed = getattr(agent, "_coldstart_claimed", None)
    if claimed is None:
        claimed = set()
        agent._coldstart_claimed = claimed

    # Claim the first family nobody has taken yet; if every family is already
    # owned (more branches than families), fall back to the branch position.
    index = None
    for candidate in range(len(cached)):
        if candidate not in claimed:
            index = candidate
            break
    if index is None:
        index = branch_index % len(cached)
    claimed.add(index)
    return cached, cached[index]


def run(agent, init_solution_path: Optional[str] = None) -> SearchNode:
    """Generate initial draft. If init_solution_path is provided and readable, use file content directly."""
    if init_solution_path:
        try:
            code = Path(init_solution_path).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read init_solution from {init_solution_path}: {e}, falling back to LLM generation")
            init_solution_path = None
        else:
            plan = "User-provided init solution."
            agent.virtual_root.add_expected_child_count()
            new_node = SearchNode(
                plan=plan,
                code=code,
                parent=agent.virtual_root,
                stage="draft",
                local_best_node=agent.virtual_root,
            )
            register_node(agent, new_node, "User-provided init solution (no LLM).", new_branch=True)
            logger.info(f"[draft] → node {new_node.id} (branch={new_node.branch_id}) [init_solution]")
            return new_node

    professional_identity = (
        "🏆 You are a Kaggle Grandmaster - a top-tier ML expert competing to WIN.\n\n"
        "**Your Standards**:\n"
        "✓ Design complete ML pipelines (data → model → training → inference)\n"
        "✓ Implement real models that LEARN from data (not baseline scripts with constants)\n"
        "✓ Generate predictions through ACTUAL MODEL INFERENCE on each sample\n"
        "✓ Compete for TOP performance, not trivial baselines\n\n"
        "Your solution will be evaluated on a real leaderboard. Treat this with professionalism.\n\n"
    )

    introduction = (
        professional_identity +
        "Now, let's begin the competition. "
        "You need to come up with an excellent and creative plan for a competitive solution "
        "and then implement this solution in Python with the quality expected of a Kaggle Grandmaster. "
        "We will now provide a description of the task."
    )
    # Cold-start family assignment (2026-11-27 v2): the MODEL proposes the method
    # families for this task (web research runs unconditionally while it decides),
    # and each parallel branch then owns one of them. This is deliberately not a
    # fixed table: the two course tasks are unrelated, so a hard-coded list would
    # smuggle a human judgement about "which methods matter" into every run.
    branch_index = _current_branch_index(agent)
    parallel = _parallel_draft_count(agent)
    families, assigned = _families_for_run(agent, parallel, branch_index)
    directive = family_directive(assigned, branch_index, parallel, families) if families else ""
    if directive:
        introduction = professional_identity + directive + (
            "\nNow design a competitive solution within the family assigned above "
            "and implement it in Python with the quality expected of a Kaggle Grandmaster. "
            "We will now provide a description of the task."
        )
    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Memory": agent.virtual_root.fetch_child_memory(),
        "Instructions": {},
    }
    prompt["Instructions"] |= prompt_resp_fmt()
    if assigned and parallel > 1:
        block = [f"This branch: `{assigned['name']}`."]
        if assigned.get("why"):
            block.append(f"Task fit: {assigned['why']}")
        block.append(
            "Your plan and implementation must be recognisably this family, so the "
            "branches of this run stay comparable alternatives rather than copies."
        )
        prompt["Instructions"]["Assigned method family"] = block
        # Retrieval moment #2: implementation-level references for this branch's
        # family, fetched once when the algorithm is about to be written.
        impl_refs = _implementation_references(agent, assigned)
        if impl_refs:
            prompt["Instructions"]["Implementation references for this family"] = [
                impl_refs,
                "Use these to get the mechanics right (APIs, data shapes, pitfalls). "
                "Adapt them to this task; do not transplant code wholesale.",
            ]

    prompt["Instructions"] |= {
        "🔬 Critical: Scientific Approach to Design": [
            "",
            "Before designing your solution, you must answer three fundamental questions:",
            "",
            "1. **WHAT makes this task unique?**",
            "   - Not generic observations like 'it's a classification task'",
            "   - What SPECIFIC patterns, challenges, or domain characteristics?",

            "",
            "2. **WHY is your approach suitable for this task?**",
            "   - Not just 'this model is good' - explain the MATCH between approach and task",
            "   - What properties of your method address the task characteristics?",

            "",
            "3. **HOW will you validate your hypothesis?**",
            "   - What outcome would confirm your approach is right?",
            "   - What outcome would suggest you need to reconsider?",

            "",
            "---",
            "",
            "⚠️ This is not a template to fill - this is how scientists think.",
            "Blindly applying standard methods without understanding WHY is not acceptable.",
            "",
            "Your plan should naturally reflect this reasoning process.",
        ],
    }

    prompt["Instructions"] |= {
        "Solution sketch guideline": [
            "- This first solution design should be relatively simple — avoid complex ensemble strategies or extensive hyperparameter searches at this stage.\n",
            "- 🎯 **CRITICAL: NOVELTY & DIVERSITY REQUIREMENT**:\n",
            "  • **Mandatory**: Your solution MUST be NOVEL compared to ALL existing attempts in Memory.\n",
            "  • **Step 1**: Carefully analyze the core idea of EACH previous attempt in Memory.\n",
            "  • **Step 2 - Choose Strategy**:\n",
            "    → **Option A (Preferred)**: Propose a COMPLETELY DIFFERENT approach exploring an untried direction.\n",
            "    → **Option B**: Build upon an existing approach BUT add significant novel insights that fundamentally change the solution.\n",
            "  • **Forbidden**: Minor variations (changing hyperparameters, swapping similar models, tweaking preprocessing).\n",
            "  • **Think**: 'Does my approach explore a fundamentally different hypothesis?' If NO → redesign.\n",
            "- Don't propose the same modelling solution but keep the evaluation the same.\n",
            "- Your plan should be concise but comprehensive: Must address WHAT/WHY/HOW (2-4 sentences each). Avoid verbosity - every sentence should add new insight. Natural length: around 8-12 sentences for a complete reasoning process.\n",
            "- Propose an evaluation metric that is reasonable for this task.\n",
            "- Don't suggest to do EDA.\n",
            "- The data is already prepared in `./input` directory. No need to unzip files.\n",
        ],
        "Coding & Execution Guidelines (CRITICAL)": [
            "- **NO PROGRESS BARS**: You MUST NOT use `tqdm`. Assume `tqdm` is not installed. Use standard Python loops only. Do not use `verbose=1`.",
            "- **MINIMAL LOGGING**: Print ONLY 1 line per epoch (e.g. loss/accuracy). Do NOT print batch-level logs.",
            "- **FINAL OUTPUT**: The VERY LAST line of execution MUST be `print(f'Final Validation Score: {score}')`. This is required for the score parser."
        ]
    }
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    prompt["Instructions"] |= prompt_leakage_prevention()

    if agent.use_coldstart and (agent.coldstart_description != "None model"):
        coldstart_guideline = [
            f"""
            **Pretrained Model Strategy**:

            • **Option A [RECOMMENDED]**: {agent.coldstart_description}
              → SOTA models with proven performance. Use for end-to-end fine-tuning OR as frozen feature extractors.

            • **Option B**: Alternative pretrained models if better suited to task characteristics.

            • **Option C**: Train from scratch / non-DL methods (only when pretraining provides no advantage).

            **CRITICAL: When using any recommended pretrained model (Option A), you MUST copy the Code template EXACTLY as provided — including model variant names, file paths, and checkpoint filenames. Only the listed weights are available locally; other variants will fail to load.**

            **Key Techniques**:
            1. **Feature Extractor Pattern**: If dataset is small or domain mismatch exists → Freeze backbone + train only final layers (or feed to XGBoost/SVM).

            2. **Mixed Precision (MANDATORY for pretrained models)**: Use `torch.cuda.amp` (autocast + GradScaler) to save memory. DO NOT manually convert to .half().

            3. **Avoid Timeouts**: #1 cause is slow data loading, NOT GPU model.
               • Use DataLoader with num_workers>=2, pin_memory=True (NOT raw for loops)
               • For large datasets + heavy backbones: Extract & cache features to disk (.npy/.h5)
            """
        ]
    else:
        coldstart_guideline = [""]

    prompt["Instructions"]["Implementation guideline"].extend(coldstart_guideline)
    prompt["Instructions"] |= get_prompt_environment(agent)
    prompt["Instructions"] |= ROBUSTNESS_GENERALIZATION_STRATEGY

    instructions = f"\n# Instructions\n\n"
    instructions += compile_prompt_to_md(prompt["Instructions"], 2)

    memory_section = ""
    if prompt.get("Memory", "").strip():
        memory_section = f"\n# Memory\nBelow is a record of previous solution attempts and their outcomes:\n {prompt['Memory']}\n"

    user_prompt = f"\n# Task description\n{prompt['Task description']}{memory_section}\n{instructions}"
    assistant_prefix = f"Let me approach this systematically.\nFirst, I'll examine the dataset:\n{agent.data_preview}"
    prompt_complete = build_chat_prompt_for_model(
        agent.acfg.code.model, introduction, user_prompt, assistant_prefix
    )
    agent.virtual_root.add_expected_child_count()

    if agent.use_stepwise_generation:
        plan, code = stepwise_plan_and_code_query(
            agent_instance=agent,
            prompt_base=prompt,
            data_preview=agent.data_preview,
            context={
                "stage": "draft",
                "memory": prompt.get("Memory", ""),
            },
        )
    else:
        plan, code = plan_and_code_query(agent, prompt_complete)
    new_node = SearchNode(plan=plan, code=code, parent=agent.virtual_root, stage="draft",
                        local_best_node=agent.virtual_root)
    register_node(agent, new_node, prompt_complete, new_branch=True)

    logger.info(f"[draft] → node {new_node.id} (branch={new_node.branch_id})")
    return new_node
