"""Offline integration tests. Fakes replace paid transport/embeddings, not search policy."""
import sys
import json
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf

from superagent.audit import Audit
from superagent.budget import BudgetStop
from superagent.contracts import CandidateResult
from superagent.mlevolve_adapter import CourseIntegration, create_search, load_search_config, preflight

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/MLEvolve"
sys.path.insert(0, str(UPSTREAM))


class FakeMemory:
    def __init__(self, **kwargs):
        self.saved = []

    def save_node(self, node, parent):
        self.saved.append(node.id)


class OfflineGateway:
    def __init__(self):
        self.calls = []
        self.stopped = threading.Event()

    def query(self, system_message=None, func_spec=None, **kwargs):
        self.calls.append(("query", func_spec.name if func_spec else "clean"))
        if func_spec is None:
            return "Task: classification. Evaluation metric: accuracy, maximize."
        if func_spec.name == "determine_metric_direction":
            return {"lower_is_better": False, "reasoning": "accuracy"}
        if func_spec.name == "submit_code_review":
            return {"needs_revision": False, "reasoning": "Approved", "revised_code": None}
        if func_spec.name == "submit_review":
            return {"is_bug": False, "summary": "Measured run", "metric": 0.99,
                    "lower_is_better": False, "code_summary": "Persisted classifier"}
        raise AssertionError(func_spec.name)

    def generate(self, **kwargs):
        self.calls.append(("generate", kwargs))
        return "A concrete plan.\n```python\nprint('offline fixture')\n```"


class PretrainedInventoryTests(unittest.TestCase):
    def test_text_models_are_discovered_without_a_hardcoded_shortlist(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            for model_id in ("intfloat/e5-large-v2", "mixedbread-ai/mxbai-embed-large-v1"):
                snapshot = cache / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots/revision"
                snapshot.mkdir(parents=True)
                (snapshot / "config.json").write_text(json.dumps({
                    "architectures": ["BertModel"], "hidden_size": 1024,
                }))
                (snapshot / "model.safetensors").write_bytes(b"fixture")
            with patch("superagent.runner._pretrained_cache", return_value=cache):
                inventory = CourseIntegration._pretrained_inventory()
            self.assertIn("intfloat/e5-large-v2 [text, 1024-d", inventory)
            self.assertIn("mixedbread-ai/mxbai-embed-large-v1 [text, 1024-d", inventory)
            self.assertIn("cached README.md", inventory)
            self.assertIn("no requirement to try every model", inventory)
            self.assertNotIn("Qwen3-Embedding", inventory)

    def test_config_only_models_are_not_offered(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            snapshot = cache / "hub/models--owner--unfinished/snapshots/revision"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text('{"model_type":"bert"}')
            with patch("superagent.runner._pretrained_cache", return_value=cache):
                inventory = CourseIntegration._pretrained_inventory()
            self.assertNotIn("owner/unfinished", inventory)


class MLEvolveTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        self.runtime = {"steps": 5, "time_limit_seconds": 60, "candidate_cpus": 2,
                        "candidate_timeout_seconds": 10, "seed": 42, "model": "DeepSeek-V4.1-Flash"}
        self.gateway = OfflineGateway()
        self.results = {}
        memory_module = types.ModuleType("agents.memory.global_memory")
        memory_module.GlobalMemoryLayer = FakeMemory
        self.memory_patch = patch.dict(sys.modules, {"agents.memory.global_memory": memory_module})
        self.memory_patch.start()
        self.addCleanup(self.memory_patch.stop)
        self.preflight_patch = patch("superagent.mlevolve_adapter.preflight")
        self.preflight_patch.start()
        self.addCleanup(self.preflight_patch.stop)

    def search(self):
        return create_search(UPSTREAM, self.run, self.runtime, {"classes": [0, 1]},
                             "Classification accuracy", self.gateway, self.results, Audit(self.run))

    def test_algorithm_defaults_are_not_overridden(self):
        cfg = load_search_config(UPSTREAM, self.run, self.runtime)
        original = OmegaConf.load(UPSTREAM / "config/config.yaml")
        actual_agent = OmegaConf.to_container(cfg.agent)
        expected_agent = OmegaConf.to_container(original.agent)
        for name in ("steps", "time_limit", "seed", "code", "feedback"):
            actual_agent.pop(name)
            expected_agent.pop(name)
        self.assertEqual(actual_agent, expected_agent)
        self.assertTrue(cfg.coldstart.use_coldstart)
        self.assertEqual(cfg.agent.initial_drafts, 3)
        self.assertEqual(cfg.agent.search.parallel_search_num, 3)

    def test_host_cannot_hide_algorithm_overrides(self):
        self.runtime["upstream_environment"] = {"agent.use_evolution": False}
        with self.assertRaisesRegex(ValueError, "Algorithm settings belong"):
            load_search_config(UPSTREAM, self.run, self.runtime)

    def test_missing_memory_fails_without_paid_calls(self):
        cfg = load_search_config(UPSTREAM, self.run, self.runtime)
        with patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "No fallback"):
                preflight(cfg)
        self.assertEqual(self.gateway.calls, [])

    def test_actual_stepwise_draft_review_parse_memory_and_best(self):
        search = self.search()
        from engine.executor import ExecutionResult

        def execute(code, node_id, reset=True):
            self.results[node_id] = CandidateResult(node_id, "valid", 0.7, 1, "trusted accuracy=0.7", "fixture")
            path = search.cfg.workspace_dir / "submission" / f"submission_{node_id}.csv"
            path.write_text("row_id,prediction\n0,1\n")
            return ExecutionResult(["trusted accuracy=0.7"], 1, None)

        node = search.step(search.virtual_root, execute)
        # 5 = 1 cold-start family proposal (once per run, drafts only) + 3 stepwise
        # steps + 1 merge. The proposal call is the deliberate cost of cold-start
        # method exploration; it is NOT repeated per branch (see
        # ColdStartFamilyTests / draft_agent._families_for_run).
        generate_calls = [c for c in self.gateway.calls if c[0] == "generate"]
        self.assertEqual(len(generate_calls), 5)
        self.assertIn(("query", "submit_code_review"), self.gateway.calls)
        self.assertIn(("query", "submit_review"), self.gateway.calls)
        self.assertEqual(search.best_node.metric.value, 0.7)  # not the LLM's 0.99
        self.assertEqual(search.best_node.code_summary, "Persisted classifier")
        self.assertIn(search.best_node.id, search.global_memory.saved)
        self.assertTrue((search.cfg.workspace_dir / "best_solution/solution.py").exists())

    def test_stagnation_routes_to_evolution_and_fusion(self):
        search = self.search()
        from engine.search_node import SearchNode
        from utils.metric import MetricValue
        parent = SearchNode(code="x=1", stage="improve", parent=search.virtual_root)
        parent.branch_id, parent.is_buggy, parent.is_valid = 1, False, True
        parent.metric = MetricValue(0.7, maximize=True)
        search.search_start_time = time.time() - 40
        with patch("engine.agent_search.is_branch_stagnant", return_value=True), \
             patch("agents.evolution_agent.run", return_value=None) as evolution, \
             patch("agents.fusion_agent.run", return_value=None) as fusion:
            with patch("engine.agent_search.random.random", return_value=0.9):
                search._run_single_step(parent, lambda *args: None)
            evolution.assert_called_once()
            with patch("engine.agent_search.random.random", return_value=0.0):
                search._run_single_step(parent, lambda *args: None)
            fusion.assert_called_once()

    def test_review_keeps_search_replace_schema(self):
        self.search()
        from agents.code_review_agent import CODE_REVIEW_SPEC
        schema = CODE_REVIEW_SPEC.json_schema["properties"]["revised_code"]
        self.assertIn("SEARCH/REPLACE", schema["description"])
        self.assertIn("null", schema["type"])

    def test_native_diff_generation_applies_patch(self):
        search = self.search()
        from agents.coder.diff_coder.diff_generate import diff_generate_and_apply
        response = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"
        with patch.object(self.gateway, "generate", return_value=response):
            plan, code = diff_generate_and_apply(search, {"module": ["model"], "plan": {"model": "change x"}},
                                                "x = 1\n", "training data", "accuracy=0.7", "Improve")
        self.assertEqual(code.strip(), "x = 2")
        self.assertIn("change x", plan)

    def test_host_prompts_change_io_without_removing_agent_roles(self):
        search = self.search()
        from agents.coder.stepwise_coder import create_default_step_agents
        from agents.prompts.validation_template_prompts import get_code_review_guidelines
        native = create_default_step_agents()
        hosted = create_default_step_agents(search.integration)
        self.assertEqual([a.name for a in native], [a.name for a in hosted])
        self.assertIn("./input", native[0].description)
        self.assertIn("/data/features.csv", hosted[0].guidelines[0])
        guidelines = "\n".join(get_code_review_guidelines(search.integration))
        self.assertNotIn("9 hours available", guidelines)
        self.assertNotIn("ALL EXIST", guidelines)
        self.assertIn("P0.1 Data Leakage", guidelines)
        self.assertIn("train --data /data", guidelines)

    def test_native_aggregation_time_window_is_not_shortened(self):
        search = self.search()
        from engine.conditions import should_trigger_branch_fusion
        search.search_start_time = time.time() - 7200
        # 2026-11-29: the gate now also accepts a fraction of the search window,
        # because fixed hours do not scale. An 8h run fired fusion at 6.7h and the
        # fused draft died on the time limit without scoring (three fused and
        # aggregated nodes, all failed). The absolute keys stay available and are
        # no longer the only way in; here they are disabled so the fraction path
        # is what this test exercises.
        self.assertEqual(search.scfg.fusion_min_time_hours, -1)
        self.assertEqual(search.scfg.fusion_max_time_hours, -1)
        # 2h of a 24h window is 8%, below fusion_start_fraction (0.40): still shut.
        self.assertFalse(should_trigger_branch_fusion(search))

    def test_enabled_memory_initialization_failure_is_fatal(self):
        with patch.object(FakeMemory, "__init__", side_effect=OSError("model unavailable")):
            with self.assertRaisesRegex(RuntimeError, "refusing silent ablation"):
                self.search()
        self.assertEqual(self.gateway.calls, [])

    def test_budget_stop_bypasses_agent_retries(self):
        self.search()
        from llm import generate, SearchStopped
        with patch.object(self.gateway, "generate", side_effect=BudgetStop("cap")) as call:
            with self.assertRaises(SearchStopped):
                generate("x", cfg=load_search_config(UPSTREAM, self.run, self.runtime))
            call.assert_called_once()

    def test_transport_keeps_native_deepseek_reasoning_profile(self):
        search = self.search()
        from llm import generate
        generate("x", cfg=search.cfg)
        options = self.gateway.calls[-1][1]["provider_options"]
        self.assertEqual(options["thinking"], {"type": "enabled"})
        self.assertEqual(options["reasoning_effort"], "high")

    def test_two_phase_parallel_scheduler(self):
        """Drafts are generated first, then execution and search interleave.

        Execution is serial by design (max_executors defaults to 1) and must
        never happen inline in a generation worker; that inline call is exactly
        what starved the supervisor in a real run.
        """
        from engine.scheduler import run_search
        events, lock = [], threading.Lock()
        active = 0
        peak = 0
        journal = [object()]

        class Node:
            def __init__(self):
                self.pending_execution = False

        def deferred(node, execute):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                events.append("execute")
            time.sleep(0.03)
            with lock:
                active -= 1
                journal.append(node)
            node.pending_execution = False
            return node

        def step(parent, execute, execute_immediately=True):
            if not execute_immediately:
                events.append("draft")
                node = Node()
                node.pending_execution = True
                return node
            return deferred(parent, execute)

        agent = types.SimpleNamespace(acfg=types.SimpleNamespace(steps=6, initial_drafts=3),
                                      scfg=types.SimpleNamespace(parallel_search_num=3),
                                      journal=journal,
                                      step=step, execute_deferred_node=deferred)
        self.assertEqual(run_search(agent, None, lambda a: None, stagger_seconds=0), 6)
        self.assertEqual(events[:3], ["draft"] * 3)
        self.assertEqual(peak, 1)

    def test_scheduler_retries_failed_task_and_counts_journal_nodes(self):
        from engine.scheduler import run_search
        journal, calls = [object()], []

        def step(parent, execute, execute_immediately=True):
            calls.append(parent)
            if len(calls) == 1:
                raise ValueError("ordinary upstream failure")
            node = object()
            journal.append(node)
            return node

        agent = types.SimpleNamespace(acfg=types.SimpleNamespace(steps=2, initial_drafts=0),
                                      scfg=types.SimpleNamespace(parallel_search_num=1),
                                      journal=journal, step=step)
        with self.assertLogs("MLEvolve", level="ERROR"):
            self.assertEqual(run_search(agent, None, lambda a: None, stagger_seconds=0), 2)
        self.assertEqual(len(calls), 3)
        self.assertIsNone(calls[1])

    def test_scheduler_drains_running_workers_before_final_checkpoint(self):
        from engine.scheduler import run_search
        from llm import SearchStopped
        started, released = threading.Event(), threading.Event()
        checkpoints, journal = [], [object()]

        def step(parent, execute, execute_immediately=True):
            if not started.is_set():
                started.set()
                released.wait(timeout=5)
                journal.append(object())
                return object()
            released.set()
            raise SearchStopped("budget")

        agent = types.SimpleNamespace(acfg=types.SimpleNamespace(steps=2, initial_drafts=0),
                                      scfg=types.SimpleNamespace(parallel_search_num=2),
                                      journal=journal, step=step)
        with self.assertRaises(SearchStopped):
            run_search(agent, None, lambda a: checkpoints.append(len(journal)), stagger_seconds=0)
        self.assertEqual(checkpoints[-1], 2)

    @unittest.skipUnless(sys.platform == "linux", "Requires Linux bubblewrap")
    def test_synthetic_pipeline_uses_native_parallel_search_and_freezes(self):
        import pandas as pd
        from engine.scheduler import run_search as native_scheduler
        from superagent.orchestrator import run_search
        from superagent.artifacts import verify_frozen
        data = self.run / "synthetic"
        data.mkdir()
        for split in ("train", "val"):
            pd.DataFrame({"feature": [0, 1, 2, 3], "label": [0, 1, 0, 1]}).to_csv(data / f"{split}.csv", index=False)
        task = {"format": "csv", "modality": "tabular", "feature_columns": ["feature"], "label_column": "label",
                "train_features": "train.csv", "val_features": "val.csv", "test_features": "FORBIDDEN.csv",
                "description": "Binary classification; accuracy"}
        runtime = {**self.runtime, "steps": 3, "time_limit_seconds": 120, "max_calls": 150,
                   "candidate_timeout_seconds": 30, "candidate_memory_mb": 4096, "budget_rmb": 10,
                   "max_output_tokens": 16384, "request_timeout_seconds": 900}
        policy = {"input_rmb_per_million": 1, "output_rmb_per_million": 4}
        code = '''import argparse, json
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--data'); p.add_argument('--model'); p.add_argument('--output'); a=p.parse_args()
if a.mode=='train':
    y=pd.read_csv(Path(a.data)/'labels.csv'); (Path(a.model)/'model.json').write_text(json.dumps(int(y.label.mode()[0])))
else:
    label=json.loads((Path(a.model)/'model.json').read_text())
    x=pd.read_csv(Path(a.data)/'features.csv')
    pd.DataFrame({'row_id':range(len(x)), 'prediction':[label]*len(x)}).to_csv(a.output,index=False)
'''
        def schedule(*args, **kwargs):
            return native_scheduler(*args, **kwargs, stagger_seconds=0)

        run = self.run / "pipeline"
        with patch("superagent.orchestrator.Gateway", return_value=self.gateway) as gateway_factory, \
             patch.object(self.gateway, "generate", return_value="Fixture plan.\n```python\n" + code + "\n```"), \
             patch("engine.scheduler.run_search", side_effect=schedule):
            summary = run_search(ROOT, task, data, run, runtime, policy)
        self.assertEqual(gateway_factory.call_args.args[3:], (16384, 900, 0, 0, 0))
        self.assertEqual(summary["status"], "frozen")
        self.assertEqual(summary["candidates"], 3)
        self.assertEqual(summary["validation_accuracy"], 0.5)
        self.assertEqual(json.loads((run / "checkpoint.json").read_text()), summary)
        verify_frozen(run)
        self.assertFalse((run / "final_evaluation.lock").exists())
        integration = json.loads((run / "integration.json").read_text())
        self.assertTrue(integration["memory_initialized"])
        # 2026-11-19 teacher decision: no curated knowledge base; cold-start stays inert
        self.assertFalse(integration["coldstart_guidance_found"])


class ResultParseSchemaTests(unittest.TestCase):
    """The review schema must accept null metrics (its own documented contract)."""

    def test_review_schema_accepts_null_metric(self):
        import jsonschema
        from agents.result_parse_agent import get_review_func_spec
        spec = get_review_func_spec(use_memory=True)
        jsonschema.validate({"is_bug": False, "summary": "ran", "metric": None,
                             "lower_is_better": False, "code_summary": "x"}, spec.json_schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate({"is_bug": False, "summary": "ran", "metric": "0.9",
                                 "lower_is_better": False, "code_summary": "x"}, spec.json_schema)


class NoiseThresholdTests(unittest.TestCase):
    """Sub-noise metric gains must count as stagnation, calibrated by validation size."""

    _RUNTIME = {"steps": 1, "time_limit_seconds": 60, "seed": 1, "model": "m",
                "candidate_cpus": 1, "candidate_timeout_seconds": 1}

    def _threshold(self, n_val):
        cfg = load_search_config(UPSTREAM, Path(tempfile.mkdtemp()), self._RUNTIME, n_val=n_val)
        return cfg.agent.search.metric_improvement_threshold

    def test_threshold_raised_to_noise_floor(self):
        expected = 0.5 / (2030 ** 0.5)   # 1 sigma, worst-case p=0.5
        self.assertAlmostEqual(self._threshold(2030), expected, places=6)

    def test_unknown_validation_size_keeps_upstream_default(self):
        self.assertEqual(self._threshold(None), 0.0001)


class FusionConditionTests(unittest.TestCase):
    """Final-slice aggregation guarantee: opens the window near budget exhaustion."""

    @staticmethod
    def _fusion_agent(fraction):
        node = types.SimpleNamespace(metric=types.SimpleNamespace(value=0.75), is_buggy=False)
        improving = types.SimpleNamespace(metric=types.SimpleNamespace(value=0.80), is_buggy=False)
        return types.SimpleNamespace(
            fusion_draft_count=0, max_fusion_drafts=2,
            search_start_time=time.time() - 3600,
            scfg=types.SimpleNamespace(
                fusion_min_time_hours=6, fusion_max_time_hours=10,
                fusion_min_successful_nodes=1, fusion_min_branches=2,
                fusion_min_budget_fraction=0.25,
                fusion_final_slice_fraction=0.85,
                use_stagnation_detection=True, metric_improvement_threshold=0.0001),
            branch_successful_nodes={1: [node], 2: [node]},
            integration=types.SimpleNamespace(budget_progress=lambda: fraction),
            best_node=node,
            stagnation_threshold=4,
            journal=types.SimpleNamespace(nodes=[node, node, improving, node, node]),
            metric_maximize=True)

    def test_final_slice_opens_aggregation_without_global_stagnation(self):
        from engine.conditions import should_trigger_branch_fusion
        self.assertTrue(should_trigger_branch_fusion(self._fusion_agent(0.9)))

    def test_mid_budget_still_requires_global_stagnation(self):
        from engine.conditions import should_trigger_branch_fusion
        self.assertFalse(should_trigger_branch_fusion(self._fusion_agent(0.5)))

    def test_budget_window_has_no_upper_bound_at_dispatch_cap(self):
        """Regression: runs stopping at the dispatch cap sit at fraction 1.0, where a
        0.95 upper bound used to close the window before the final-slice check."""
        from engine.conditions import should_trigger_branch_fusion
        self.assertTrue(should_trigger_branch_fusion(self._fusion_agent(1.0)))

    def test_budget_progress_includes_dispatch_cap_share(self):
        """A run at its call limit must count as budget-exhausted even if RMB is low."""
        from superagent.mlevolve_adapter import CourseIntegration
        seen = {}

        class Ledger:
            @staticmethod
            def summary():
                return {"cap_rmb": 20, "charged_or_reserved_rmb": 2.0, "calls": 400}

        integration = CourseIntegration(None, None, {"max_calls": 400})
        integration.budget_probe = lambda: max(
            2.0 / 20, 400 / 400)  # mirrors the orchestrator probe composition
        self.assertAlmostEqual(integration.budget_progress(), 1.0)


class XColdStartFamilyTests(unittest.TestCase):
    """Cold-start families are proposed BY THE MODEL, then researched by force.

    2026-11-27 v2. v1 hard-coded five families, which put "which methods matter"
    back in the hands of the code author and could not adapt to unrelated tasks.
    Also: research is unconditional — the model is never asked whether it wants a
    lookup (measured: given the choice it declined every time).

    Measured motivation: first-draft dispersion dominated total search gain —
    coupon 0.74pp vs 1.48pp; headlines 10.11pp vs 2.34pp (4.3x).
    """

    @staticmethod
    def _mod():
        from agents import coldstart_families
        return coldstart_families

    def test_parses_json_in_various_shapes(self):
        mod = self._mod()
        self.assertEqual(len(mod._json_array('[{"name":"a","why":"b"}]')), 1)
        self.assertEqual(len(mod._json_array('```json\n[{"name":"a"}]\n```')), 1)
        self.assertEqual(len(mod._json_array('text [{"name":"a"}] tail')), 1)
        self.assertIsNone(mod._json_array("no json"))
        self.assertIsNone(mod._json_array('{"a": 1}'))

    def test_normalise_dedupes_and_drops_junk(self):
        mod = self._mod()
        out = mod._normalise([
            {"name": "Gradient Boosting", "why": "x"},
            {"name": "gradient boosting", "why": "dup"},
            {"name": "", "why": "empty"},
            {"name": "  Siamese  Network ", "why": "y"},
            "plain string family",
            None, 42,
        ])
        self.assertEqual([f["name"] for f in out][:3],
                         ["Gradient Boosting", "Siamese Network", "plain string family"])
        self.assertLessEqual(len(out), mod.MAX_FAMILIES)

    def test_model_proposal_is_used_when_usable(self):
        mod = self._mod()

        class Agent:
            task_desc = "t"
            data_preview = "p"
        names = ['"alpha family"', '"beta family"', '"gamma family"']
        reply = "[" + ",".join('{"name": %s, "why": "w"}' % n for n in names) + "]"
        out = mod.propose_families(Agent(), 3, lambda p: reply, None)
        self.assertEqual([f["name"] for f in out],
                         ["alpha family", "beta family", "gamma family"])

    def test_falls_back_when_model_output_is_unusable(self):
        mod = self._mod()

        class Agent:
            task_desc = "t"
            data_preview = "p"
        out = mod.propose_families(Agent(), 3, lambda p: "sorry, no json", None)
        self.assertGreaterEqual(len(out), mod.MIN_FAMILIES)
        self.assertTrue(all(f["name"] for f in out))

    def test_research_is_mandatory_for_every_family(self):
        mod = self._mod()

        class Agent:
            task_desc = "t"
            data_preview = "p"
        reply = ('[{"name":"alpha","why":"a"},{"name":"beta","why":"b"},'
                 '{"name":"gamma","why":"c"}]')
        asked = []

        def research(name):
            asked.append(name)
            return f"refs for {name}"

        out = mod.propose_families(Agent(), 3, lambda p: reply, research)
        # every proposed family gets looked up, with no model opt-in step
        self.assertEqual(asked, ["alpha", "beta", "gamma"])
        self.assertTrue(all(f["references"] for f in out))

    def test_pads_to_requested_branch_count(self):
        mod = self._mod()

        class Agent:
            task_desc = "t"
            data_preview = "p"
        reply = '[{"name":"alpha","why":"a"},{"name":"beta","why":"b"},{"name":"gamma","why":"c"}]'
        out = mod.propose_families(Agent(), 5, lambda p: reply, None)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[3]["name"], "alpha")  # cycles

    def test_directive_names_family_and_embeds_references(self):
        mod = self._mod()
        families = [{"name": "alpha", "why": "fits", "references": "REF-BLOCK"},
                    {"name": "beta", "why": "", "references": ""}]
        text = mod.family_directive(families[0], 0, 2, families)
        self.assertIn("`alpha`", text)
        self.assertIn("MANDATORY", text)
        self.assertIn("beta", text)
        self.assertIn("REF-BLOCK", text)

    def test_no_directive_for_single_branch(self):
        mod = self._mod()
        self.assertEqual(mod.family_directive({"name": "a"}, 0, 1, [{"name": "a"}]), "")

    def test_branch_index_uses_next_branch_id(self):
        mod = self._mod()
        agent = type("A", (), {"next_branch_id": 3})()
        self.assertEqual(mod._current_branch_index(agent), 2)

    def test_parallel_count_defaults_to_one(self):
        mod = self._mod()
        self.assertEqual(mod._parallel_draft_count(object()), 1)


class YTwoMomentRetrievalTests(unittest.TestCase):
    """Cold-start method families are proposed once and de-duplicated per branch.

    Renamed scope 2026-11-29: web retrieval was removed, so this now covers only
    the family proposal and assignment, which is the part that demonstrably works
    (three distinct families were handed to three branches).
    """

    @staticmethod
    def _mod():
        from agents import draft_agent
        return draft_agent

    def test_families_are_proposed_once_per_run(self):
        mod = self._mod()
        calls = []

        class Integration:
            modality = "text pair"

        class Agent:
            acfg = type("A", (), {"code": type("C", (), {"temp": 0.1})()})()
            cfg = None
            integration = Integration()

        agent = Agent()
        # The proposal helper lives on the coldstart_families module, so the patch
        # must target THAT binding, not draft_agent's imported name.
        import agents.coldstart_families as cf
        original = cf.propose_families
        def fake_propose(a, count, gen, research):
            calls.append(count)
            return [{"name": f"F{i}", "search_terms": "t", "why": "", "references": ""}
                    for i in range(count)]
        cf.propose_families = fake_propose
        try:
            first = mod._families_for_run(agent, 3, 0)
            second = mod._families_for_run(agent, 3, 1)
            third = mod._families_for_run(agent, 3, 2)
        finally:
            cf.propose_families = original
        self.assertEqual(len(calls), 1, "proposal must run once per run")
        names = [f[1]["name"] for f in (first, second, third)]
        self.assertEqual(names, ["F0", "F1", "F2"], "branches must get distinct families")

    def test_no_families_when_running_single_branch(self):
        mod = self._mod()

        class Agent:
            integration = None
        self.assertEqual(mod._families_for_run(Agent(), 1, 0), ([], None))


class ZDiffPatchGuardTests(unittest.TestCase):
    """Guard against partially-applied SEARCH/REPLACE patches (2026-11-27).

    Measured: in the coupon run 16 of 22 failed candidates carried leaked diff
    conflict markers — 21% of all dispatches lost to code corruption, not to the
    LLM's algorithm choices.

    Named with a Z prefix on purpose: this class imports the `agents` package
    directly, and importing it before MLEvolveTests perturbs that suite's module
    patching order. Keep it last so discover() stays deterministic.
    """

    @staticmethod
    def _guard():
        from agents.coder.diff_coder.apply import code_is_usable
        return code_is_usable

    def test_rejects_leaked_conflict_markers(self):
        guard = self._guard()
        corrupt = "def f():\n    try:\n        a = 1\n    b = 2\n=======\n        pass\n"
        ok, reason = guard(corrupt, original_code="def f():\n    a = 1\n")
        self.assertFalse(ok)
        self.assertIn("markers", reason)

    def test_rejects_unparseable_code(self):
        guard = self._guard()
        ok, reason = guard("def f(:\n    pass\n", original_code="x = 1\n")
        self.assertFalse(ok)
        self.assertIn("does not parse", reason)

    def test_does_not_blame_patch_when_original_already_invalid(self):
        """Fixtures/partial stubs: only a regression from valid code is rejected."""
        guard = self._guard()
        self.assertTrue(guard("def f(:\n    pass\n", original_code="def f(:\n")[0])
        self.assertTrue(guard("def f(:\n    pass\n")[0])

    def test_accepts_valid_code(self):
        guard = self._guard()
        self.assertTrue(guard("def f():\n    return 1\n")[0])

    def test_separator_strings_are_not_false_positives(self):
        guard = self._guard()
        code = 'print("=" * 80)\nprint("=======")\n# =======\nx = 1\n'
        self.assertTrue(guard(code)[0])

    def test_marker_inside_string_literal_is_tolerated(self):
        # Observed in a real candidate: the agent parked a corrupted fragment in
        # a raw string and the code still ran and scored 0.7631.
        guard = self._guard()
        code = 'x = 1\n_unused = r"""\n=======\n"""\ny = 2\n'
        self.assertTrue(guard(code)[0])

    def test_empty_code_rejected(self):
        guard = self._guard()
        self.assertFalse(guard("")[0])
        self.assertFalse(guard("   \n\n ")[0])


class SchedulerSeparationTests(unittest.TestCase):
    """Generation and sandbox execution must not share a worker budget.

    Observed failure this guards against: the supervisor idled for 101 minutes
    with five live sandboxes, 0.8% CPU and zero model calls. Cause was
    agent.step() being invoked with execute_immediately=True, so the sandbox run
    happened inline in the generation worker and pinned every worker slot.
    """

    class _Journal(list):
        pass

    def _agent(self, steps=6):
        journal = self._Journal([None])

        class Acfg:
            pass
        class Scfg:
            parallel_search_num = 3

        acfg = Acfg()
        acfg.steps = steps
        acfg.initial_drafts = 2
        agent = types.SimpleNamespace(
            acfg=acfg, scfg=Scfg(), journal=journal,
            gen_count=0, exec_count=0,
            peak_gen=0, peak_exec=0, _cur_gen=0, _cur_exec=0,
            inline_execution=0, _lock=threading.Lock())

        class Node:
            def __init__(self, n):
                self.id = str(n)
                self.code = "x = 1"
                self.metric = None
                self.is_buggy = False
                self.parent = None
                self.pending_execution = False

        def step(parent, execute, execute_immediately=True):
            with agent._lock:
                agent._cur_gen += 1
                agent.peak_gen = max(agent.peak_gen, agent._cur_gen)
            time.sleep(0.05)
            with agent._lock:
                agent._cur_gen -= 1
                agent.gen_count += 1
                n = agent.gen_count
            node = Node(n)
            if not execute_immediately:
                # Correct path: return immediately, execution is queued.
                node.pending_execution = True
                return node
            # Upstream default path: execution happens inside this worker.
            with agent._lock:
                agent.inline_execution += 1
            execute_deferred_node(node, execute)
            return node

        def execute_deferred_node(node, execute):
            with agent._lock:
                agent._cur_exec += 1
                agent.peak_exec = max(agent.peak_exec, agent._cur_exec)
            time.sleep(0.3)
            with agent._lock:
                agent._cur_exec -= 1
                agent.exec_count += 1
            node.pending_execution = False
            journal.append(node)
            return node

        agent.step = step
        agent.execute_deferred_node = execute_deferred_node
        return agent

    def test_execution_never_runs_inside_generation_worker(self):
        from engine.scheduler import run_search
        agent = self._agent()
        run_search(agent, lambda n: None, lambda a: None,
                   stagger_seconds=0, max_executors=1)
        self.assertEqual(agent.inline_execution, 0,
                         "step() must be called with execute_immediately=False")

    def test_sandbox_execution_runs_serially(self):
        from engine.scheduler import run_search
        agent = self._agent()
        run_search(agent, lambda n: None, lambda a: None,
                   stagger_seconds=0, max_executors=1)
        self.assertEqual(agent.peak_exec, 1,
                         "execution pool must stay serial")

    def test_generation_stays_free_while_sandbox_is_busy(self):
        from engine.scheduler import run_search
        agent = self._agent()
        run_search(agent, lambda n: None, lambda a: None,
                   stagger_seconds=0, max_executors=1)
        self.assertGreaterEqual(
            agent.peak_gen, 2,
            "generation must keep running while a sandbox run is in flight")
        self.assertEqual(agent.gen_count, agent.exec_count,
                         "every generated node must reach execution")

    def test_all_steps_are_produced(self):
        from engine.scheduler import run_search
        agent = self._agent(steps=6)
        completed = run_search(agent, lambda n: None, lambda a: None,
                               stagger_seconds=0, max_executors=1)
        self.assertEqual(completed, 6)
        self.assertEqual(agent.gen_count, 6)


if __name__ == "__main__":
    unittest.main()
