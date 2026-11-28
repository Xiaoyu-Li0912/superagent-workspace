"""Linux bubblewrap runner: minimal root, no host home/mnt/network or secrets."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Read-only pretrained weights for candidate models (2026-11-28 team decision).
#
# Why: the model-runtime contract lets the Agent choose its own architecture and
# tools, and a pretrained sentence encoder is a TOOL, not task knowledge. Without
# one, candidates must learn text representations from scratch: measured on the
# headlines task, a self-trained nn.Embedding + transformer reached 0.6193 while
# the same task with a frozen pretrained encoder reached 0.7436-0.7511 (+12pp).
# Earlier runs DID try (`EncoderHeadlineFeaturizer` with all-MiniLM-L6-v2) and
# failed with "[Errno -3] Temporary failure in name resolution" — the sandbox has
# no network and no cache mount, so 600s was consumed by retries.
#
# The mount stays read-only and offline: weights only, no network, no writes,
# and the candidate still cannot read the host home. DSH_HF_CACHE may point at a
# different cache; when the directory is absent the mount is skipped so the
# sandbox keeps working exactly as before.
HF_CACHE_CANDIDATES = (
    "~/.cache/huggingface",
    "/home/qli867/.cache/huggingface",
)


def _pretrained_cache():
    """First existing HuggingFace cache directory, or None."""
    override = os.environ.get("DSH_HF_CACHE")
    for raw in ((override,) if override else ()) + HF_CACHE_CANDIDATES:
        path = Path(os.path.expanduser(raw))
        if path.is_dir():
            return path.resolve()
    return None


class Sandbox:
    def __init__(self, timeout=300, memory_mb=4096, cpus=2):
        if sys.platform != "linux":
            raise RuntimeError("Candidate isolation requires Linux/WSL with bubblewrap")
        self.timeout, self.memory_mb, self.cpus = timeout, memory_mb, cpus
        self.environment = Path(sys.prefix).resolve()
        if self.environment == Path("/usr") or not str(self.environment).startswith("/opt/"):
            raise RuntimeError("Use dedicated /opt virtual environment; never bind a home directory")
        self.hf_cache = _pretrained_cache()

    def command(self, code, data, model, output, mode):
        cmd = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL",
               "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
               "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--ro-bind", str(self.environment), str(self.environment),
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/etc",
               "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
               "--ro-bind", str(code.resolve()), "/solution.py",
               "--ro-bind", str(data.resolve()), "/data",
               "--bind" if mode == "train" else "--ro-bind", str(model.resolve()), "/model",
               "--bind", str(output.resolve()), "/output", "--chdir", "/tmp"]
        env = {"PATH": f"{self.environment}/bin:/usr/bin", "HOME": "/tmp", "LANG": "C.UTF-8",
               "OPENBLAS_NUM_THREADS": str(self.cpus), "OMP_NUM_THREADS": str(self.cpus),
               "MKL_NUM_THREADS": str(self.cpus), "PYTHONNOUSERSITE": "1"}
        if self.hf_cache is not None:
            # Weights are readable, network stays off, and HF must not try to
            # phone home (offline mode makes it resolve from the local cache).
            cmd += ["--ro-bind", str(self.hf_cache), "/hf-cache"]
            env |= {"HF_HOME": "/hf-cache", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        for key, value in env.items():
            cmd += ["--setenv", key, value]

        cmd += [str(self.environment / "bin/python"), "-I", "-B", "/solution.py", mode,
                "--data", "/data", "--model", "/model"]
        if mode == "predict":
            cmd += ["--output", "/output/predictions.csv"]
        # Avoid preexec_fn in the parallel scheduler: Python locks inherited by
        # forked children can deadlock before exec. Native tools apply limits.
        allowed = sorted(os.sched_getaffinity(0))[:self.cpus]
        return ["prlimit", f"--as={self.memory_mb * 1024**2}",
                f"--cpu={self.timeout}:{self.timeout + 1}", f"--fsize={512 * 1024**2}",
                "--nofile=256", "--core=0", "--", "taskset", "--cpu-list",
                ",".join(map(str, allowed))] + cmd

    def run(self, code, data, model, output, mode, log):
        model.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        # File redirection plus RLIMIT_FSIZE bounds adversarial output; no unbounded PIPE.
        with log.open("wb") as stream:
            process = subprocess.Popen(self.command(code, data, model, output, mode), stdout=stream,
                                       stderr=subprocess.STDOUT, env={"PATH": "/usr/bin:/bin"},
                                       start_new_session=True)
            try:
                process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise TimeoutError(f"Candidate {mode} exceeded {self.timeout}s")
            finally:
                # Namespace PID 1 exiting kills surviving children as well.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        text = log.read_bytes()[-16000:].decode("utf-8", errors="replace")
        if process.returncode:
            raise RuntimeError(f"Candidate {mode} exited {process.returncode}:\n{text}")
        return time.monotonic() - start, text
