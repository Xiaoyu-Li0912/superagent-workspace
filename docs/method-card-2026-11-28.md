# Method card: what the Agent chose, and what it was told

Run: `runs/headlines-clean-20261128-132612`, candidate `8e9ba5eaa9c2`
Written 2026-11-28. Companion to `bottleneck-audit-2026-11-27.md`.

## The result

| | val accuracy |
|---|---|
| baseline (majority class) | 0.5117 |
| previous best, self-trained embedding (2026-11-19) | 0.7085 |
| **this candidate** | **0.7372** |
| delta | **+2.87 pp** |

`result.json` records `status=valid`, and the supervisor re-scored it in a fresh
process ("fresh-process reload passed"), so the number does not come from the
candidate's own stdout.

Caveat: the run was interrupted by a WSL restart before `freeze.json`, so there
is **no** `best/` directory and no `summary.json`. The score is real; the run is
not formally closed.

## What the Agent actually built

Self-described in the file header:

> The encoder (BAAI/bge-base-en-v1.5) is a FROZEN text->vector converter:
> CLS-pooled, L2-normalised embeddings are cached to disk once and reused; it is
> never placed in an optimiser. A lightweight classifier (siamese interaction
> head / flat MLP / regularised logistic regression) is trained on top of
> [A, B, A-B, A*B, cos, style].

Structure:

1. **Frozen encoder.** `AutoModel.from_pretrained(...).eval()`, all encoding
   inside `torch.no_grad()`. Search for `requires_grad_(False)`: absent — freezing
   is achieved by never registering the parameters with an optimiser and never
   calling backward through them. `.eval()` appears 3x, `no_grad` 2x.
2. **Encode once, cache to disk.** `emb_cache/emb_matrix.npy` is 43.3 MB plus
   `emb_keys.json` at 1.3 MB. 14,428 unique headlines x 768 dims x 4 bytes =
   44.3 MB, which matches exactly. Nothing is re-encoded per fold.
3. **Feature block, 3,091 dims** (`4 * EMB_DIM + COS_DIM + N_STYLO`):
   `[A, B, A-B, A*B, cos(A,B), 18 stylometric scalars]`. Stylometry is
   `_headline_stats` + `_pair_stylometry` — length, punctuation, casing, digits.
4. **Three heads, all trained on the frozen features:**
   - `SiameseInteractionNet` — the interaction head over [A, B, A-B, A*B, cos]
   - `FlatPairMLP` — plain MLP on the concatenated vector
   - `build_linear_baseline(C=0.1)` — regularised logistic regression
5. **Two-stage hyperparameter search:**
   `_search_hparams` runs 3 folds and 8 epochs, then `_search_linear_C`; the final
   fit uses 5 folds and 15 epochs (`SEARCH_FOLDS=3`, `FINAL_FOLDS=5`,
   `SEARCH_EPOCHS=8`, `FINAL_EPOCHS=15`). This is coarse-to-fine, matching rule (C).
6. **Three seeds persisted** (`nn_seed0/1/2.pt`), and `SoftBCELoss` for label
   smoothing. The blend is fitted out-of-fold rather than hard-coded, matching
   rule (D).
7. Constants: `ENCODER_NAME="BAAI/bge-base-en-v1.5"`, `EMB_DIM=768`,
   `MAX_SEQ_LEN=64`, `ENCODE_BATCH=64`, `GRAD_CLIP=1.0`.

### Rule-B compliance, measured

The three heads are 529,575 parameters each, **1,588,725 in total**, plus a
3,092-weight linear model. Against the rule-B ceiling this run would allow
(16602 sequences x 56 tokens / 20 = 46,485) that is **34x over**.

So rule (B) was **not** satisfied as written. Two honest readings:

- The bound is stated for parameters "learned from scratch". These heads sit on
  frozen high-quality 768-d features, so the effective information per parameter
  is far higher than for a from-scratch model; the bound is arguably
  mis-specified for a frozen-backbone setup.
- Or the Agent simply exceeded it and got away with it, because the features
  carry the signal.

Either way this is a **specification gap worth fixing**: rule (B) needs a
separate clause for "parameters trained on top of frozen features", otherwise a
correct design is being measured with the wrong ruler.

## The prompt the Agent saw

Two parts, both dumped verbatim by `dump_prompt.py`.

**(1) `CANDIDATE_CONTRACT`** — the course submission format: the two argparse
subcommands, input/output files, no label leakage, fresh-process predict, save
all preprocessing under `--model`, no network or pip, and that the supervisor
scores independently.

**(2) `MODELLING_DISCIPLINE`** — five sections, all of them environment facts or
general practice:

- (A) weights are mounted read-only at `/hf-cache`; an encoder is a
  text-to-vector converter, must stay frozen, encode once and reuse, fail loudly
  rather than falling back to zeros.
- (B) size learned-from-scratch models at `params <= tokens / 20`; judge sparse
  models by activations per weight instead.
- (C) at least 7 grid points, then refine around the optimum.
- (D) fit blend weights out-of-fold and validate against the best single member.
- (E) abandon a direction that trails by more than ~2 points.

**(3) `environment()`** — the packages that are actually importable (probed at
runtime, not a fixed list), and the model ids physically present in the cache.

### Leakage audit

| checked | result |
|---|---|
| task identity (`headline`, `CTR`, `coupon`, `restaurant`, datalake names) | none |
| our scores (0.6193 / 0.7436 / 0.6958 / 0.7085 / ...) | none |
| our token and parameter counts (248,516 / 150,603 / 12,426 / ...) | none |
| our candidate designs (`sparse linear`, `gradient-boosted`, `siamese`, `dim 32`, `vocab 2000`) | none |
| our run statistics (`67%`, `13 of 72`) | none |
| library names | only what `importlib.util.find_spec` reports as installed |
| model ids | only what is physically in `/hf-cache` |

Earlier drafts of this section **did** leak: they quoted our own measurements
(0.6193 vs 0.7436, 248,516 tokens, "the smallest transformer config we tried",
"67% of candidates", "13 of 72 candidate slots"). That was rewritten on
2026-11-28 after it was pointed out that handing the Agent our experiment log
defeats the purpose of an autonomous search. The current text for section (A)
still says an encoder "must stay frozen" — that is method guidance, not a result,
and it is what stopped the earlier fine-tuning attempt. Whether even that counts
as too much help is a judgement call for the team.

## Reuse on other tasks, including image tasks

**Transferable as-is (task-agnostic):**

- (B) capacity vs data — any modality.
- (C) coarse-then-fine hyperparameter search — any modality.
- (D) out-of-fold blending, validated against the best member — any modality.
- (E) abandon a stalled direction — any search loop.
- The runtime contract wording (subcommands, no leakage, fresh-process reload).

**Text-only — must be rewritten per modality:**

- (A) as written says "TEXT-TO-VECTOR CONVERTER", and `token`, `post-tokenisation`
  and `text-to-vector` each appear. On an image task the equivalent is a frozen
  vision backbone and the unit is patches, not tokens.
- `/hf-cache` currently lists only two text encoders
  (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-v2-m3`). An image task needs an
  image backbone in the cache or this whole section is inert.

**Where the image case genuinely differs:**

- Preprocessing is not optional. Resize / normalise / augmentation must match the
  backbone, so "encode once and cache" is much more expensive (a cached tensor is
  far larger than a 768-float vector) and augmentation defeats the cache.
- Fine-tuning is far more attractive than on tabular text, so the "keep it
  frozen" rule may be wrong there, and it would need a stated condition rather
  than an absolute.
- Rule (B) has no meaningful reading for images: "tokens" is not well defined.

**Concrete recommendation:** make section (A) modality-parameterised — a
`modality` field already exists on `CourseIntegration` — so it renders
"text-to-vector encoder" or "frozen vision backbone" as appropriate, and keep
(B)-(E) shared. Also fix the rule-(B) gap above by adding a clause for
parameters trained on frozen features.

## What is still unverified

- No formal `freeze.json` / `best/` for this run; the score is from
  `result.json` only.
- The candidate self-reported 0.7121 while the supervisor measured 0.7372; the
  supervisor number is the one to trust, but the discrepancy is unexplained.
- Rule (B) non-compliance above needs a decision, not a workaround.
- Whether the +2.87 pp is stable across reruns is untested.
