"""Course I/O integration; search policy and defaults belong to third_party/MLEvolve."""
import importlib.util
import json
import math
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .audit import write_json
from .contracts import CANDIDATE_CONTRACT, MODELLING_DISCIPLINE


class CourseIntegration:
    def __init__(self, profile, results, runtime, budget_probe=None, error_researcher=None,
                 method_researcher=None):
        self.profile, self.results, self.runtime = profile, results, runtime
        self.budget_probe = budget_probe
        self.error_researcher = error_researcher
        self.method_researcher = method_researcher

    @property
    def modality(self):
        """Task modality from the profile; used only to qualify a method query."""
        try:
            return str(self.profile.get("modality", "") or "")
        except Exception:
            return ""

    def budget_progress(self):
        """Fraction of the authorized run resources consumed (settled + reserved).

        Optional explicit course interface; lets upstream trigger logic react to
        consumption progress when wall-clock progress is unrepresentative (early
        protective stops). Returns the max of budget and dispatch-cap fractions.
        Returns None when unavailable.
        """
        if self.budget_probe is None:
            return None
        try:
            fraction = float(self.budget_probe())
        except Exception:
            return None
        if not (fraction == fraction):  # NaN guard
            return None
        return max(0.0, min(1.0, fraction))

    def method_research_family(self, family_name, search_terms=""):
        """MANDATORY web lookup for a model-proposed method family.

        Called at exactly two moments, both in cold start:
          1. proposing the families for the run
          2. a branch turning its family into concrete code
        The model is not asked whether it wants this — the supervisor always
        performs it, because exploration is the goal. `search_terms` are the
        model's own COMMON technical terms (see MethodResearcher.research_family:
        a made-up family name alone returns nothing). Only task/dataset identity
        is refused. Returns "" when unavailable or nothing relevant was found.
        """
        if self.method_researcher is None:
            return ""
        try:
            return self.method_researcher.research_family(
                family_name, modality=self.modality, search_terms=search_terms) or ""
        except Exception:
            return ""

    def instructions(self):
        return CANDIDATE_CONTRACT + MODELLING_DISCIPLINE + (
            f"\nActual execution limits: {self.runtime['candidate_cpus']} CPU threads, "
            f"{self.runtime.get('candidate_memory_mb', 4096)} MB address space, "
            f"{self.runtime['candidate_timeout_seconds']} seconds per train/predict process."
        )

    def environment(self):
        # Report what is actually importable, rather than naming a fixed set:
        # naming specific libraries nudges the Agent towards them.
        probe = ("numpy", "pandas", "sklearn", "scipy", "statsmodels",
                 "catboost", "lightgbm", "xgboost", "PIL", "torch",
                 "transformers", "sentence_transformers", "faiss")
        packages = [name for name in probe if importlib.util.find_spec(name) is not None]
        return {"Installed Packages": "CPU environment; " + ", ".join(packages) + ". "
                "No network and no pip installs. Consult the execution contract; "
                "do not assume the upstream benchmark's GPU/packages are available.",
                "Pretrained Model Cache": self._pretrained_inventory()}

    @staticmethod
    def _pretrained_inventory():
        """Read-only local model cache, so the candidate knows what it can load.

        Offline sandbox: only these weights exist. Naming any other hub id fails,
        and earlier runs lost their whole budget retrying a download (measured:
        '[Errno -3] Temporary failure in name resolution', 600s exhausted).
        """
        from .runner import _pretrained_cache
        cache = _pretrained_cache()
        if cache is None:
            return ("None mounted. Do NOT attempt to load any pretrained model; "
                    "it cannot be downloaded.")
        names = []
        hub = cache / "hub"
        if hub.is_dir():
            for entry in sorted(hub.iterdir()):
                if not entry.name.startswith("models--"):
                    continue
                # models--ORG--NAME -> ORG/NAME
                parts = entry.name[len("models--"):].split("--")
                if len(parts) >= 2:
                    names.append("/".join(parts))
        listed = ", ".join(names) if names else "none"
        return (f"Read-only, fully offline cache mounted at /hf-cache "
                f"(HF_HOME=/hf-cache, HF_HUB_OFFLINE=1). Weights present: {listed}. "
                f"Nothing else can be loaded — any other hub id fails and burns the "
                f"time budget in retries. Large encoders need a few GB of address "
                f"space to map; the configured limit above is sufficient for the "
                f"smaller ones. Whether to use any of these, and how, is your "
                f"decision.")


    def data_preview(self):
        return json.dumps(self.profile, ensure_ascii=False)

    def validate(self, node):
        result = self.results[node.id]
        node.is_valid = result.status == "valid"
        if not node.is_valid:
            node.is_buggy = True
        return node.is_valid

    def authoritative_review(self, node, response):
        result = self.results[node.id]
        response = dict(response)
        # Preserve LLM analysis/code summary and bug judgement; only the measured
        # score comes from the supervisor, never from generated stdout.
        response["metric"] = result.metric
        response["summary"] = response.get("summary", "") + "\n" + result.diagnostics
        if result.status != "valid":
            response["is_bug"] = True
        return response


def _noise_aware_threshold(runtime, n_val, current):
    """Statistical noise floor of the validation metric (1 sigma of a binomial proportion).

    With n validation rows, two equally-good models' measured accuracies differ by
    ~sigma = 0.5/sqrt(n) (worst-case p=0.5) purely by sampling luck. Sub-noise metric
    gains are indistinguishable from luck; treating them as improvements keeps
    stagnation detection permanently silent (observed in course runs). Raises the
    upstream threshold to the noise floor when the validation size is known;
    returns `current` unchanged otherwise. Never weakens the upstream value.
    """
    try:
        sigma_factor = float(runtime.get("metric_improvement_noise_sigma", 1.0))
    except (TypeError, ValueError):
        sigma_factor = 1.0
    if not n_val or n_val <= 0 or sigma_factor <= 0:
        return current
    sigma = 0.5 / math.sqrt(n_val)
    return max(float(current), sigma * sigma_factor)


def load_search_config(upstream, run, runtime, n_val=None):
    cfg = OmegaConf.load(upstream / "config/config.yaml")
    overrides = runtime.get("upstream_environment", {})
    allowed = {"agent.memory_embedding_device", "agent.memory_embedding_model_path",
               "agent.search.num_gpus", "pretrain_model_dir", "torch_hub_dir"}
    for key, value in overrides.items():
        if key not in allowed:
            raise ValueError(f"Algorithm settings belong in third_party/MLEvolve/config/config.yaml: {key}")
        OmegaConf.update(cfg, key, value)
    cfg._set_flag("allow_objects", True)
    cfg.workspace_dir = run / "mlevolve"
    cfg.log_dir = run / "mlevolve"
    cfg.workspace_dir.mkdir(parents=True, exist_ok=True)
    (cfg.workspace_dir / "submission").mkdir(exist_ok=True)
    cfg.agent.steps = runtime["steps"]
    cfg.agent.time_limit = runtime["time_limit_seconds"]
    cfg.agent.seed = runtime["seed"]
    cfg.cpu_number = runtime["candidate_cpus"] * cfg.agent.search.parallel_search_num
    cfg.exec.timeout = runtime["candidate_timeout_seconds"]
    cfg.use_grading_server = False
    cfg.exp_name = "course_classification_task"
    cfg.exp_id = "course_classification"
    cfg.agent.search.metric_improvement_threshold = _noise_aware_threshold(
        runtime, n_val, cfg.agent.search.metric_improvement_threshold)
    for key in ("task_json_path", "model_json_path"):
        path = Path(cfg.coldstart[key])
        cfg.coldstart[key] = str(path if path.is_absolute() else upstream / path)
    for stage in (cfg.agent.code, cfg.agent.feedback):
        stage.model = runtime["model"]
        stage.api_key = ""
        stage.base_url = ""
    return cfg


def preflight(cfg):
    if cfg.agent.use_global_memory:
        required = ("torch", "sentence_transformers", "faiss", "rank_bm25")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError("MLEvolve memory is enabled; install its dependencies before running: "
                               + ", ".join(missing) + ". No fallback to memory-disabled search.")


def create_search(upstream: Path, run: Path, runtime, profile, description, gateway, results, audit,
                  n_val=None, error_researcher=None, method_researcher=None):
    upstream = upstream.resolve()
    sys.path.insert(0, str(upstream))
    from llm import set_transport
    from engine.agent_search import AgentSearch
    from engine.search_node import Journal
    from engine.coldstart import build_guidance_description
    from utils.seed import set_global_seed

    cfg = load_search_config(upstream, run, runtime, n_val)
    preflight(cfg)
    if cfg.coldstart.use_coldstart:
        cfg.coldstart.description = build_guidance_description(cfg)
    OmegaConf.save(cfg, run / "mlevolve-effective.yaml")
    set_transport(gateway)
    set_global_seed(runtime["seed"])
    def budget_probe():
        summary = gateway.ledger.summary()
        cap = float(summary.get("cap_rmb") or 0.0)
        if cap <= 0:
            return None
        fractions = [float(summary.get("charged_or_reserved_rmb", 0.0)) / cap]
        max_calls = int(runtime.get("max_calls") or 0)
        if max_calls > 0:
            fractions.append(float(summary.get("calls", 0)) / max_calls)
        return max(fractions)

    search = AgentSearch(description, cfg, Journal(), integration=CourseIntegration(profile, results, runtime, budget_probe, error_researcher, method_researcher))
    write_json(run / "integration.json", {
        "algorithm_config": "third_party/MLEvolve/config/config.yaml",
        "effective_config": "mlevolve-effective.yaml",
        "integration": "explicit course execution/metric hooks; no monkey patches",
        "memory_initialized": search.global_memory is not None,
        "coldstart_guidance_found": cfg.coldstart.description != "None model",
    })
    audit.event("mlevolve_initialized", memory_initialized=search.global_memory is not None)
    return search
