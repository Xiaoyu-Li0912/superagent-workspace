"""Course I/O integration; search policy and defaults belong to third_party/MLEvolve."""
import importlib.util
import json
import math
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .audit import write_json
from .contracts import CANDIDATE_CONTRACT, MODELLING_DISCIPLINE


def _model_input_kind(entry):
    """What input type a cached model accepts, read from its own files.

    Returns a short label used in the environment report. This only describes the
    artefact; it does not say which task should use it.
    """
    import json as _json
    snaps = sorted(p for p in (entry / "snapshots").glob("*") if p.is_dir())
    if not snaps:
        return "unknown"
    snap = snaps[0]
    has_img = (snap / "preprocessor_config.json").exists()
    cfg = {}
    try:
        cfg = _json.loads((snap / "config.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    arch = " ".join(cfg.get("architectures") or []) or cfg.get("model_type", "")
    low = arch.lower()
    text_hint = any(k in low for k in ("bert", "roberta", "sentence", "t5", "gpt"))
    vision_hint = any(k in low for k in ("vit", "clip", "siglip", "vision", "swin",
                                         "convnext", "deit", "dinov2", "dino"))
    if has_img and vision_hint and text_hint:
        return "image and text"
    if has_img:
        return "image pixels"
    if text_hint:
        return "text"
    return "text" if (snap / "vocab.txt").exists() or (snap / "tokenizer.json").exists() else "unknown"


def _model_facts(entry):
    """(input_kind, embed_dim, weight_mb) read from the artefact, or None values."""
    import json as _json
    snaps = sorted(p for p in (entry / "snapshots").glob("*") if p.is_dir())
    kind = _model_input_kind(entry)
    if not snaps:
        return kind, None, None
    snap = snaps[0]
    dim = None
    try:
        cfg = _json.loads((snap / "config.json").read_text(encoding="utf-8"))
        dim = (cfg.get("hidden_size") or cfg.get("projection_dim")
               or cfg.get("vision_config", {}).get("hidden_size"))
    except Exception:
        pass
    weight = 0
    for f in snap.iterdir():
        if f.is_file() and f.name.endswith((".safetensors", ".bin")) and f.stat().st_size > 0:
            weight += f.stat().st_size
    return kind, dim, (weight / 1e6 if weight else None)


class CourseIntegration:
    def __init__(self, profile, results, runtime, budget_probe=None, error_researcher=None):
        self.profile, self.results, self.runtime = profile, results, runtime
        self.budget_probe = budget_probe
        self.error_researcher = error_researcher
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

        Each entry reports its INPUT TYPE, read from the model's own files, so a
        candidate can match an encoder to the data it was given. Nothing here
        recommends a model for a particular task: the choice stays with the
        candidate and must follow the schema it observes.
        """
        import json as _json
        from .runner import _pretrained_cache
        cache = _pretrained_cache()
        if cache is None:
            return ("None mounted. Do NOT attempt to load any pretrained model; "
                    "it cannot be downloaded.")
        hub = cache / "hub"
        entries = []
        if hub.is_dir():
            for entry in sorted(hub.iterdir()):
                if not entry.name.startswith("models--"):
                    continue
                parts = entry.name[len("models--"):].split("--")
                if len(parts) < 2:
                    continue
                model_id = "/".join(parts)
                kind, dim, mb = _model_facts(entry)
                if mb is None:
                    # Weights absent: naming it would only waste the time budget.
                    continue
                bits = [kind]
                if dim:
                    bits.append(f"{dim}-d")
                bits.append(f"{mb:.0f}MB weights")
                entries.append(f"{model_id} [{', '.join(bits)}]")
        listed = "; ".join(entries) if entries else "none"
        return (f"Read-only, fully offline cache mounted at /hf-cache "
                f"(HF_HOME=/hf-cache, HF_HUB_OFFLINE=1). Loadable models, with the "
                f"input each accepts, its embedding width and weight size: {listed}. "
                f"Nothing else can be loaded — any other hub id fails and burns the "
                f"time budget in retries. A text encoder rejects images and an image "
                f"encoder rejects strings. Encoders with larger weights need more "
                f"address space to map. Read the selected model's cached README.md "
                f"and SentenceTransformer modules/configs under /hf-cache/hub/"
                f"models--<owner>--<name>/snapshots/ for its pooling, normalization "
                f"and task-specific prefix conventions. Do not assume retrieval "
                f"query/document prompts apply to classification or symmetric pairs. "
                f"Compare promising encoders within the available experimental "
                f"budget; there is no requirement to try every model. "
                f"Which of these to use, and how, is your "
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
                  n_val=None, error_researcher=None):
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

    search = AgentSearch(description, cfg, Journal(), integration=CourseIntegration(profile, results, runtime, budget_probe, error_researcher))
    write_json(run / "integration.json", {
        "algorithm_config": "third_party/MLEvolve/config/config.yaml",
        "effective_config": "mlevolve-effective.yaml",
        "integration": "explicit course execution/metric hooks; no monkey patches",
        "memory_initialized": search.global_memory is not None,
        "coldstart_guidance_found": cfg.coldstart.description != "None model",
    })
    audit.event("mlevolve_initialized", memory_initialized=search.global_memory is not None)
    return search
