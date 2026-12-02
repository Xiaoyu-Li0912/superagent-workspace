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
    loaded; list it before naming a model. Any other hub id fails and burns the
    whole time limit in retries. The environment report lists what is present,
    with the input type each model accepts.

    DECIDE BY THE DATA, NOT BY HABIT. Three cases, and they call for different
    plans:

    * No unstructured input — every column is numeric or categorical. There is
      nothing for an encoder to read. Do not load one; build the model from the
      columns directly (encodings, splits, interactions, a strong tabular
      learner). Spending the budget on an encoder here buys nothing.

    * Text — free-form strings in one or more columns. A sentence encoder maps
      each string to one vector. For a pair task (two texts per row, predict
      which is preferred) the difference between the two vectors is usually more
      informative than either vector alone; consider also their elementwise
      product and cosine similarity.

    * Images — a path column pointing at files. An image encoder maps each file
      to one vector. Two families are usually available: contrastive image-text
      backbones and self-supervised vision backbones. They differ in resolution,
      embedding width and in what they capture (semantic match versus fine
      visual detail), so pick after looking at the label definition and a few
      real images, and state why in your plan.

    Whichever you pick, load it through its own processor:
        AutoImageProcessor.from_pretrained(...)   or the model's tokenizer
    and persist that processor object so prediction replays the identical
    transform. Hand-rolled resize/normalise/colour-order silently degrades
    features.

    THE ENCODER IS A FROZEN INPUT-TO-VECTOR CONVERTER, NOT PART OF YOUR MODEL.
    Call it to turn inputs into vectors, store the vectors, and train your
    classifier on top. Do not put its parameters in your optimiser. Fine-tuning
    a large encoder on CPU does not fit the per-process limit, and it converts a
    fixed tool into millions of parameters the training rows cannot support.

    CONVERT ONCE, TO DISK, OUTSIDE THE FOLDS. Encoding dominates the cost, and
    doing it in the wrong place turns a 3-minute job into an hour.

    Three rules, in order of how much they matter:

    1. Convert the WHOLE training set once, before any cross-validation split,
       and write the vectors to a file under --model. An in-memory dict is not
       enough: cross-validation loops that rebuild the featuriser per fold pay
       the full cost once per fold. Measured on a text-pair task: a candidate
       caching only in memory spent the entire 3600 s process limit and was
       discarded with no score, while the same task with a disk cache finished
       in 33-49 minutes and scored.

    2. Key the cache by the normalised input text (a hash of the cleaned
       string), not by row index, so duplicate inputs cost nothing and predict
       reuses what train already computed.

    3. Budget the pass before you commit. One forward pass over the whole
       training set divided by your per-item throughput gives the floor for any
       plan that touches every row; multiply by the fold count if you skip rule
       1. If that floor approaches the process limit, reduce the FOLD COUNT —
       the encoder is the part that buys accuracy, folds only stabilise the
       estimate. Keep the encoder; cut the evaluation expense.

    Augmentation conflicts with caching: augmented inputs cannot reuse a cache
    keyed by the original file. Decide up front which regime you are in, and
    keep the encoder frozen either way.

    CHECK THE COLUMN LIST BEFORE GUESSING ITS TYPES. The schema file names the
    columns; a separate modality hint tells you what the task is. Do not
    re-derive the modality from the data and then reject the columns you were
    given: measured, one candidate read the two text columns correctly, ran its
    own type detector over them, found nothing, and raised
    'Expected at least two text columns ... found []; columns=[...]' eight
    seconds into training. Trust the declared column names; if a detector you
    wrote disagrees with the schema, the detector is wrong. Make a detector
    return the columns it was told about rather than an empty list, and assert
    the result is non-empty before building features.

    If a model cannot be loaded or does not accept your input, fail loudly and
    change approach. Never continue with zero-filled or random placeholder
    features: that yields a plausible score from noise and hides the failure.

    WHEN AN OPTIONAL COMPONENT FAILS, DEGRADE AND KEEP THE SCORE, BUT CHECK YOUR
    OWN API CALLS FIRST. A member that raises on a wrong keyword argument is a
    bug in your code, not a reason to abandon the plan silently: measured, one
    candidate lost its neural ensemble member to
    `binary_cross_entropy_with_logits(label_smoothing=...)`, which that call
    does not accept, and finished with a weaker single model. Verify the
    signature you call against the installed version before wiring it into a
    pipeline, and if a member still fails, say so in the log with the exception
    type rather than swallowing it.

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

