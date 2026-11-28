from dataclasses import dataclass, asdict
from typing import Literal


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    status: Literal["valid", "failed"]
    metric: float | None
    elapsed_seconds: float
    diagnostics: str
    artifact_dir: str

    def to_dict(self):
        return asdict(self)


CANDIDATE_CONTRACT = """
COURSE CONTRACT OVERRIDES ANY KAGGLE OR UPSTREAM INSTRUCTIONS:
The FINAL assembled solution.py must implement argparse subcommands:
  python solution.py train --data /data --model /model
  python solution.py predict --data /data --model /model --output /output/predictions.csv
Train input: /data/features.csv, /data/labels.csv (one column 'label'), /data/schema.json.
Predict input: /data/features.csv, /data/schema.json; NO labels. Never use validation
or test labels for training or preprocessing. Training gets ONLY training rows.
Save ALL learned preprocessing, model, and label mapping under --model. Prediction
runs in a NEW PROCESS with --model read-only and must load, not refit, the pipeline.
features.csv has no target and row order is authoritative. Output exactly columns
row_id,prediction; row_id is 0..N-1 in input order; prediction is an ORIGINAL label.
Use the installed packages reported by the host environment and the standard library.
Execution resources/packages are described by the host environment, not a course
prohibition on GPU/deep learning. No internet or pip installs in candidate sandboxes.
For images, features contains sandbox-relative image paths.
Use schema modality/feature names and training data, not a dataset name lookup.
The supervisor computes accuracy independently on held-out predictions and provides
aggregate feedback. Internal holdout/CV on TRAINING rows is allowed, but do not
invent supervisor validation scores or use held-out validation labels.
Do NOT create Kaggle submissions, read ./input, or access unknown files.
The final script needs both subcommands protected by if __name__ == '__main__'.
Persist a complete usable model within the host's configured resource limits.
During staged generation, output only the requested module; during diff generation
or code review, use the requested SEARCH/REPLACE format. This contract constrains
the final assembled script, not the intermediate agent response format.
"""

# ---------------------------------------------------------------------------
# Runtime capabilities and modelling practice (2026-11-28).
#
# These are ENVIRONMENT FACTS and GENERAL METHODOLOGY only. They deliberately
# contain no experimental results, no candidate designs, no scores and no task
# knowledge: telling the Agent what scored well in an earlier run would hand it
# the answer and defeat the point of autonomous search. Every number quoted below
# is a measured property of the HOST (timings, sizes), never a model result.
# ---------------------------------------------------------------------------
MODELLING_DISCIPLINE = """
RUNTIME CAPABILITIES AND MODELLING PRACTICE.

(A) PRETRAINED WEIGHTS ARE MOUNTED READ-ONLY AT /hf-cache.
    The sandbox has no network (HF_HOME=/hf-cache, HF_HUB_OFFLINE=1,
    TRANSFORMERS_OFFLINE=1). Only weights already in that directory can be
    loaded; list it before naming a model. Any other hub id will fail, and a
    failed download burns the whole time limit in retries.
    An encoder is a TEXT-TO-VECTOR CONVERTER, not part of your model. Use it the
    way you would use a tokenizer: call it to turn text into vectors, keep those
    vectors, and train your classifier on top. Do not put its parameters in your
    optimiser — it must stay frozen. Fine-tuning a large encoder on CPU does not
    fit the time budget, and it turns a fixed tool into millions of parameters
    that the training rows cannot support.
    Convert once and reuse. Encoding is the dominant cost, so convert every
    UNIQUE input exactly once and persist or cache the result rather than
    recomputing it per fold. Measure throughput yourself before committing to a
    plan that depends on it.
    If a model cannot be loaded, fail loudly and change approach. Never continue
    with zero-filled or random placeholder features: that produces a plausible
    score from noise and hides the failure.

(B) SIZE THE MODEL TO THE DATA, COUNTING TOKENS.
    For any model whose parameters are LEARNED FROM SCRATCH, keep
        trainable_parameters <= (total training tokens) / 20
    counting every token the model consumes across the whole training set (for
    tabular data, count encoded feature values; for text, count post-tokenisation
    tokens). Compute this before choosing widths or depths and state it in your
    plan. Sparse models are judged differently: what matters is how often each
    weight is actually exercised, so require average non-zero activations per
    weight of at least 5. Too large overfits; too small underfits. Pick the
    largest model that satisfies the bound, and prefer reusing pretrained
    capacity over learning new capacity from a small corpus.

(C) SEARCH EACH HYPERPARAMETER PROPERLY.
    A one-dimensional grid needs at least 7 points over a real range, and once
    the optimum is located, re-search a finer grid around it. Never leave a
    regularisation strength, learning rate, dropout or mixing weight at a single
    untested value, and do not assume a default transfers.

(D) VALIDATE ANY ENSEMBLE AGAINST ITS BEST MEMBER.
    Fit blend weights out-of-fold rather than hard-coding a ratio. Combine only
    members of comparable quality and low error correlation — a weak member drags
    a vote down, and correlated members add nothing. Report the ensemble's score
    next to its best single member and drop the ensemble if it does not win.

(E) ABANDON A DIRECTION THAT IS NOT PROGRESSING.
    If a line of work trails the current best by more than roughly 2 points after
    a few attempts, stop investing in it and move the budget to whichever
    direction is still improving. Do not keep tuning a plateau, and do not spend
    the final portion of the budget on approaches that have already stalled.
"""

