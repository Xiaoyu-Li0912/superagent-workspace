"""Cold-start method-family discovery.

2026-11-27 design (v2). Why the previous attempt was wrong:

  v1 hard-coded five method families (GBDT / linear / neural / instance /
  probabilistic). That put the "which methods are worth trying" judgement back
  in the hands of whoever wrote the code, which is exactly the knowledge this
  project may not pre-supply. It also cannot adapt: the two course tasks are
  nothing alike, so a fixed list is either wrong for one of them or too coarse
  for both.

  v2 asks the MODEL to propose the families for the task at hand, with web
  research available while it decides, then gives one family to each cold-start
  branch. Every research call is mandatory (performed unconditionally by the
  supervisor) and every model call is billed through the normal gateway.

Measured motivation (docs/method-research.md §7.1): first-draft dispersion
dominated total search gain — coupon 0.74pp vs 1.48pp; headlines 10.11pp vs
2.34pp (4.3x). The starting point decides the ceiling, so exploration has to
happen at cold start.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, List, Optional

logger = logging.getLogger("MLEvolve")

MAX_FAMILIES = 6
MIN_FAMILIES = 3

PROPOSAL_PROMPT = """You are planning how to explore solution strategies for the machine
learning task below, BEFORE any solution has been written.

# Task
{task}

# Data preview
{data_preview}

# What you must produce
Propose {count} genuinely DIFFERENT method families that are each plausible for this task.
A method family is a distinct approach to modelling, not a hyperparameter variant: two
families must not be "LightGBM" and "LightGBM with more trees".

For each family give:
  - name: a short label (3-6 words) naming the idea
  - search_terms: 2-4 COMMON ENGLISH TECHNICAL terms that would find existing
    implementations of this approach (e.g. "learning to rank", "pairwise ranking",
    "tw tower", "gradient boosting"). Use words that appear in real library docs
    and repository titles, NOT the invented label — a made-up phrase like
    "antisymmetric sparse difference" matches nothing on a code search engine.
  - why: one sentence on why it suits THIS task's structure

Requirements:
- The families must be mutually different in mechanism, not in tuning.
- At least one family should be something you would NOT reach for by default, so that
  this run explores outside your first instinct.
- Do not include dataset names, column names, product names or competition names in the
  family names or search terms — those are refused by the research step.

Reply with ONLY a JSON array, no prose, no code block:
[{{"name": "...", "search_terms": "...", "why": "..."}}, ...]"""


def _current_branch_index(agent):
    """0-based index of the cold-start branch about to be created.

    IMPORTANT: `register_node(..., new_branch=True)` assigns and increments
    `agent.next_branch_id` only AFTER this draft returns. So `next_branch_id` is
    the SAME for every draft generated before the first one registers, and using
    it directly gave every branch family #0 (observed in the 2026-11-27 16:12
    smoke: two branches both got 'Antisymmetric Sparse Difference Linear Model').

    The number of branches already registered therefore identifies the slot:
    when 0 branches exist this is branch 0, when 1 exists it is branch 1, and so
    on. Falls back to the counter when the registry is unavailable.
    """
    try:
        registered = len(getattr(agent, "branch_all_nodes", {}) or {})
    except Exception:
        registered = 0
    if registered:
        return registered
    try:
        return max(0, int(getattr(agent, "next_branch_id", 1)) - 1)
    except Exception:
        return 0



def _parallel_draft_count(agent):
    """How many cold-start drafts this run intends to produce in parallel."""
    for getter in (lambda: agent.cfg.search.parallel_search_num,
                   lambda: agent.acfg.search.parallel_search_num):
        try:
            value = int(getter())
            if value > 0:
                return value
        except Exception:
            continue
    return 1


def _json_array(text):
    """Pull the first JSON array out of a model reply (tolerates prose/fences)."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", str(text))
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start:end + 1])
    except Exception:
        return None
    return value if isinstance(value, list) else None


def _normalise(raw, limit=MAX_FAMILIES) -> List[dict]:
    """Keep only well-formed families with a usable name, de-duplicated."""
    out, seen = [], set()
    for item in raw or []:
        if isinstance(item, str):
            name, why, terms = item, "", ""
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("family") or "").strip()
            why = str(item.get("why") or item.get("reason") or "").strip()
            terms = str(item.get("search_terms") or item.get("terms") or "").strip()
        else:
            continue
        name = re.sub(r"\s+", " ", name).strip(" .-*`\"'")
        if not name or len(name) > 80:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "why": why[:300],
                    "search_terms": re.sub(r"\s+", " ", terms)[:120]})
        if len(out) >= limit:
            break
    return out


def _fallback_families(count):
    """Last-resort families if the model cannot produce a usable list.

    Deliberately generic and mechanism-level only. This is a degradation path so
    a cold start never fails outright; it is logged so the run report shows the
    proposal step did not work.
    """
    pool = [
        {"name": "gradient-boosted trees", "why": "strong default for structured features"},
        {"name": "linear or sparse models", "why": "high bias, low variance on wide features"},
        {"name": "neural network", "why": "learns interactions without manual features"},
        {"name": "instance or similarity based", "why": "local structure, no global fit"},
        {"name": "probabilistic or decomposition", "why": "explicit latent structure"},
    ]
    return pool[:max(MIN_FAMILIES, min(count, len(pool)))]


def propose_families(agent, count, generate_fn, research_fn=None):
    """Ask the model for `count` method families; research each one if possible.

    Returns a list of {"name", "why", "references"} dicts. `generate_fn` performs
    a billed model call; `research_fn(name)` performs the (unconditional) web
    lookup for a family and returns a text block or "".
    """
    prompt = PROPOSAL_PROMPT.format(
        task=str(getattr(agent, "task_desc", "") or "")[:4000],
        data_preview=str(getattr(agent, "data_preview", "") or "")[:3000],
        count=count,
    )
    families: List[dict] = []
    try:
        reply = generate_fn(prompt)
    except Exception as error:
        logger.warning(f"[coldstart] family proposal call failed: {error}")
        reply = None

    families = _normalise(_json_array(reply))
    if len(families) < MIN_FAMILIES:
        logger.warning(
            f"[coldstart] model proposed {len(families)} usable families "
            f"(need {MIN_FAMILIES}); falling back to generic pool"
        )
        families = _fallback_families(count)
    else:
        logger.info(f"[coldstart] model proposed {len(families)} families: "
                    f"{[f['name'] for f in families]}")

    if research_fn is not None:
        for family in families:
            try:
                family["references"] = research_fn(
                    family["name"], family.get("search_terms", "")) or ""
            except TypeError:
                # Older integration signature without search_terms.
                try:
                    family["references"] = research_fn(family["name"]) or ""
                except Exception as error:
                    logger.warning(f"[coldstart] research failed for {family['name']!r}: {error}")
                    family["references"] = ""
            except Exception as error:
                logger.warning(f"[coldstart] research failed for {family['name']!r}: {error}")
                family["references"] = ""
    else:
        for family in families:
            family["references"] = ""

    # Pad to `count` by cycling, so every branch still gets its own family even
    # if the model returned fewer than there are branches.
    if count > len(families):
        base = list(families)
        i = 0
        while len(families) < count:
            families.append(dict(base[i % len(base)]))
            i += 1
    return families[:max(count, MIN_FAMILIES)]


def family_directive(family, index, total, all_families):
    """Prompt block that puts one branch onto its assigned family."""
    if not family or total <= 1:
        return ""
    others = [f["name"] for j, f in enumerate(all_families) if j != index]
    lines = [
        f"🎯 **MANDATORY COLD-START ASSIGNMENT — this branch: `{family['name']}`**",
        "",
        f"This run explores {total} DIFFERENT method families as separate branches, and "
        f"THIS branch owns `{family['name']}`. The other branches cover: "
        f"{', '.join(others) if others else 'n/a'}.",
        "",
        f"**Why this family suits the task**: {family.get('why') or 'n/a'}",
        "",
        "**Requirement**: design and implement your solution as a genuine member of "
        f"`{family['name']}`. Do not drift back to a generic ensemble of everything; the "
        "value of this run comes from the branches being different approaches that can "
        "be compared and later combined.",
    ]
    references = family.get("references") or ""
    if references:
        lines += [
            "",
            "## Web references for this family (retrieved by the supervisor; UNVERIFIED)",
            references,
            "Study the approach in these references. Do not copy code that does not fit "
            "this task's data and execution limits.",
        ]
    return "\n".join(lines)
