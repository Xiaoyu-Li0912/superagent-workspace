# Locally extracted and modified for AIAA3102; see MLEvolve/LOCAL_CHANGES.md.
"""Two-phase scheduling from run.py, reusable with an external execution callback.

Initial drafts are generated sequentially, then deferred execution and search
continuations share a thread pool. Selection/actions remain in AgentSearch.
"""
import time
import logging
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

logger = logging.getLogger("MLEvolve")


def run_search(agent, execute, checkpoint, should_stop=lambda: False, stagger_seconds=10,
               max_workers=None, max_executors=None):
    total = agent.acfg.steps
    workers = max_workers or agent.scfg.parallel_search_num
    # Generation and execution are separated on purpose. A worker that blocks on
    # a multi-hour candidate run cannot accept a newly generated node, and with
    # only parallel_search_num workers the whole search stalls while sandboxes
    # are still busy (observed: 101 minutes of idle supervisor with five live
    # sandboxes and zero model calls). Generation stays in this pool; deferred
    # execution gets its own, so a long run never occupies a generation slot.
    #
    # The execution pool is deliberately ONE worker, not parallel_search_num.
    # parallel_search_num means "how many branches the search explores at once",
    # which stays untouched. Sandbox execution is a different axis, and running
    # it serially keeps the number of threads touching shared agent state
    # (search tree, memory, budget ledger) at its upstream level instead of
    # doubling it. Candidates that take hours are the reason the supervisor
    # stalled; a queue in front of them costs nothing the search needs.
    executors = max_executors or 1
    pending = []
    for _ in range(min(agent.acfg.initial_drafts, total)):
        if should_stop():
            break
        try:
            node = agent.step(None, execute, execute_immediately=False)
            if node is not None:
                pending.append(node)
        except Exception:
            logger.exception("Initial draft generation failed; continuing as in run.py")

    futures = set()
    gen_futures = set()
    completed = len(agent.journal) - 1
    executor = ThreadPoolExecutor(max_workers=workers)
    exec_pool = ThreadPoolExecutor(max_workers=executors)

    def run_execute(node):
        """Deferred sandbox execution; runs only in exec_pool."""
        return agent.execute_deferred_node(node, execute)

    try:
        for node in pending:
            if should_stop():
                break
            futures.add(exec_pool.submit(run_execute, node))
            if stagger_seconds and node is not pending[-1]:
                time.sleep(stagger_seconds)

        def submit(parent=None):
            # execute_immediately=False is the whole point: agent.step() must
            # return as soon as the code is written and reviewed, so the worker
            # is free for the next node. With the default True, step() calls
            # exec_callback() inline (agent_search.py) and a multi-hour candidate
            # run pins a generation worker — that is what idled the supervisor
            # for 101 minutes with five live sandboxes and zero model calls.
            f = executor.submit(agent.step, parent, execute,
                                execute_immediately=False)
            futures.add(f)
            gen_futures.add(f)

        # Search width counts GENERATION only. Queued sandbox runs are a
        # separate axis; counting them here would let execution crowd out
        # generation, which is the same starvation in a different disguise.
        # The total budget, however, must count generation AND queued execution:
        # generation is far faster than a sandbox run, so limiting on
        # `completed` alone lets the tree run away past acfg.steps.
        def inflight():
            return len(futures)

        while (len(gen_futures) < min(workers, total - completed)
               and completed + inflight() < total
               and not should_stop()):
            submit()
        while completed < total:
            done, _ = wait(futures, return_when=FIRST_COMPLETED, timeout=1)
            if not done:
                continue
            for future in done:
                futures.discard(future)
                was_generation = future in gen_futures
                gen_futures.discard(future)
                try:
                    produced = future.result()
                except Exception:
                    logger.exception("Search task failed; continuing from virtual root as in run.py")
                    produced = None
                checkpoint(agent)

                # step() returns a SearchNode. With execute_immediately=False it
                # comes back with pending_execution set, so hand it to the
                # execution pool instead of running it in this worker.
                # execute_deferred_node appends to the journal, which advances
                # `completed` through the single source of truth.
                node = produced
                if node is not None and getattr(node, "pending_execution", False):
                    futures.add(exec_pool.submit(run_execute, node))
                completed = len(agent.journal) - 1
                if completed >= total:
                    break
                if (len(gen_futures) < min(workers, total - completed)
                        and completed + inflight() < total
                        and not should_stop()):
                    submit(None)

        # Let queued sandbox runs finish so the journal holds every result the
        # budget already paid for before the caller freezes a best node.
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.discard(future)
                try:
                    future.result()
                except Exception:
                    logger.exception("Execution task failed during drain")
                completed = len(agent.journal) - 1
        return completed
    except BaseException:
        # Running calls have already reserved budget. Drain them and persist
        # their usage; never freeze while workers can still mutate candidates.
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        exec_pool.shutdown(wait=True, cancel_futures=True)
        checkpoint(agent)
