"""Search conditions: should_trigger_branch_fusion, is_branch_stagnant, is_globally_stagnant."""

import logging
import time

logger = logging.getLogger("MLEvolve")


def budget_fraction(agent):
    """Consumed-budget fraction from the optional course integration probe, else None."""
    integration = getattr(agent, "integration", None)
    probe = getattr(integration, "budget_progress", None)
    if probe is None:
        return None
    try:
        value = probe()
    except Exception:
        return None
    if value is None:
        return None
    return max(0.0, min(1.0, float(value)))


def _consumed_fractions(agent, elapsed_time):
    """(time_fraction, budget_fraction) consumed, either may be None."""
    limit_s = float(getattr(agent, "time_limit", 0) or 0)
    t = (elapsed_time / limit_s) if limit_s > 0 else None
    return t, budget_fraction(agent)


def _fusion_window_open(scfg, elapsed_time, agent):
    """Whether the fusion gate is open.

    2026-11-29 policy: TIME OR BUDGET REACHING 90% OPENS THE GATE IMMEDIATELY.
    Rationale: an 8h run fired fusion at 6.7h and the fused draft died on the
    time limit without scoring (three fused/aggregated nodes, all failed). The
    final fusion must still have room to run, so once 90% of either the clock or
    the money is gone, stop waiting for the stagnation conditions and fuse now.

    Below 90%, the absolute-hour window and the stagnation conditions in
    should_trigger_branch_fusion() decide instead.
    """
    force_at = float(getattr(scfg, "fusion_force_fraction", 0.90))
    t_frac, b_frac = _consumed_fractions(agent, elapsed_time)
    if t_frac is not None and t_frac >= force_at:
        return True, "time-90"
    if b_frac is not None and b_frac >= force_at:
        return True, "budget-90"

    lo_h = float(getattr(scfg, "fusion_min_time_hours", -1) or -1)
    hi_h = float(getattr(scfg, "fusion_max_time_hours", -1) or -1)
    if lo_h >= 0 and hi_h >= 0 and lo_h * 3600 <= elapsed_time <= hi_h * 3600:
        return True, "time"

    start_f = float(getattr(scfg, "fusion_start_fraction", -1) or -1)
    end_f = float(getattr(scfg, "fusion_end_fraction", -1) or -1)
    limit_s = float(getattr(agent, "time_limit", 0) or 0)
    if start_f >= 0 and end_f > start_f and limit_s > 0:
        if start_f * limit_s <= elapsed_time <= end_f * limit_s:
            return True, "window"

    return False, ""


def should_trigger_branch_fusion(agent) -> bool:
    """Whether to run a cross-branch fusion draft now.

    Policy (2026-11-29), matching the requested design:

    1. OVERRIDE — if 90% of the time limit or 90% of the budget is consumed, fuse
       immediately. Waiting for stagnation at that point is how the previous 8h
       run lost all three of its fusion/aggregation drafts: they were created
       after the window had effectively closed and never produced a score.

    2. STAGNATION — otherwise, fuse as soon as any branch has failed to beat its
       own best for `branch_stagnation_threshold` (3) consecutive extensions. The
       first remedy is that branch's own history; once other branches hold better
       nodes, they become the reference set. Which references are actually used is
       decided by the fusion agent, not here.

    Guards kept: at least `fusion_min_branches` branches with
    `fusion_min_successful_nodes` scored nodes each, so a fusion has material to
    work with, and `max_fusion_drafts` as a very large finite cap (100) purely to
    stop a pathological loop.
    """
    if agent.fusion_draft_count >= agent.max_fusion_drafts:
        return False

    if not agent.search_start_time:
        return False

    scfg = agent.scfg
    elapsed_time = time.time() - agent.search_start_time

    successful_branches = [
        bid for bid, nodes in agent.branch_successful_nodes.items()
        if len(nodes) >= scfg.fusion_min_successful_nodes
    ]
    if len(successful_branches) < scfg.fusion_min_branches:
        return False

    window_open, window_path = _fusion_window_open(scfg, elapsed_time, agent)
    if window_open:
        logger.info(
            f"Branch fusion forced via {window_path} at {elapsed_time/3600:.1f}h "
            f"with {len(successful_branches)} successful branches")
        return True

    threshold = int(getattr(scfg, "branch_stagnation_threshold", 3))
    stagnant = [bid for bid in successful_branches
                if is_branch_stagnant(agent, bid, threshold)]
    if stagnant:
        logger.info(
            f"Branch fusion via branch stagnation at {elapsed_time/3600:.1f}h: "
            f"branches {stagnant} did not beat themselves in {threshold} extensions")
        return True

    return False


def is_branch_stagnant(agent, branch_id: int, threshold: int = 3) -> bool:
    """True if branch has no improvement over branch best for the last threshold attempts."""
    if not getattr(agent.scfg, "use_stagnation_detection", True):
        return False
    if branch_id not in agent.branch_successful_nodes:
        return False

    successful_nodes = agent.branch_successful_nodes[branch_id]
    if len(successful_nodes) < 1:
        return False

    maximize = agent.metric_maximize if agent.metric_maximize is not None else True

    sorted_nodes = sorted(
        successful_nodes,
        key=lambda n: n.metric.value if n.metric and n.metric.value is not None else (
            float('-inf') if maximize else float('inf')),
        reverse=maximize
    )

    branch_best_metric = sorted_nodes[0].metric.value
    if branch_best_metric is None:
        return False

    consecutive_no_improvement = 0
    max_consecutive = threshold

    recent_nodes = successful_nodes[-max_consecutive:] if len(
        successful_nodes) >= max_consecutive else successful_nodes

    for node in recent_nodes:
        if node.metric and node.metric.value is not None:
            if maximize:
                if node.metric.value >= branch_best_metric:
                    break
            else:
                if node.metric.value <= branch_best_metric:
                    break
            consecutive_no_improvement += 1

    if consecutive_no_improvement >= len(recent_nodes) and len(recent_nodes) >= 2:
        logger.info(
            f"Branch {branch_id} stagnant: {consecutive_no_improvement} consecutive attempts "
            f"didn't exceed branch best {branch_best_metric}")
        return True

    return False


def is_globally_stagnant(agent) -> bool:
    """True if no significant improvement in the last window_size nodes."""
    if not getattr(agent.scfg, "use_stagnation_detection", True):
        return False
    if not agent.best_node or not agent.best_node.metric:
        return False

    window_size = agent.stagnation_threshold

    if len(agent.journal.nodes) < window_size:
        return False

    recent_nodes = agent.journal.nodes[-window_size:]
    current_best_metric = agent.best_node.metric

    for node in recent_nodes:
        if node.is_buggy is False and node.metric and node.metric.value is not None:
            if agent.metric_maximize:
                improvement = node.metric.value - current_best_metric.value
            else:
                improvement = current_best_metric.value - node.metric.value

            if improvement > agent.scfg.metric_improvement_threshold:
                return False

    logger.info(f"Global stagnation detected: no improvement beyond threshold in last {window_size} nodes")
    return True


def should_trigger_aggregation(agent) -> bool:
    """Whether to aggregate many branches into one new starting point.

    2026-11-29 policy: triggered when the GLOBAL best has not improved for
    `topk_stagnation_threshold` (6) consecutive journal steps — the aggregation
    signal is about the whole search stalling, not about one branch.

    The 90%-of-time-or-budget override applies here too: near the end of the
    authorized window the search may still be creeping upward within noise, and
    an aggregation that only fires after full stagnation never gets to run.
    """
    if agent.fusion_draft_count >= agent.max_fusion_drafts:
        return False
    if not agent.search_start_time:
        return False

    scfg = agent.scfg
    elapsed_time = time.time() - agent.search_start_time
    window_open, window_path = _fusion_window_open(scfg, elapsed_time, agent)
    if window_open and window_path.endswith("-90"):
        logger.info(f"Aggregation forced via {window_path} at {elapsed_time/3600:.1f}h")
        return True

    successful = [bid for bid, nodes in agent.branch_successful_nodes.items()
                  if len(nodes) >= scfg.fusion_min_successful_nodes]
    if len(successful) < 2:
        return False

    if is_globally_stagnant(agent):
        logger.info(
            f"Aggregation via global stagnation at {elapsed_time/3600:.1f}h "
            f"across {len(successful)} branches")
        return True
    return False
