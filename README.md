# Reward-guided benchmarker–judge–solver experiment

Implementation of Experiment 1 in the supplied research proposal. The benchmarker and judge are frozen. Only the solver's LoRA adapters are trained. The first domain is bounded, exact arithmetic, with questions rendered from validated expressions so a generated natural-language question cannot contradict its metadata.

## Installation

Use Python 3.10–3.12 on a single GPU machine. The default solver is `Qwen/Qwen2.5-0.5B-Instruct`, and the benchmarker is `Qwen/Qwen2.5-1.5B-Instruct`. Models are loaded sequentially. GPU memory requirements depend on configuration. Start with a small pilot before budgeting a full run.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the PyTorch build appropriate for your GPU using pytorch.org if needed.
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiment1 --run runs/demo demo
```

The demo requires only Python's standard library. It tests the data pipeline using an explicitly labeled fixture judge and solver, without training or claiming research results. The model integration test uses a tiny randomly initialized Qwen model locally, trains real LoRA weights, saves/reloads its adapter, and samples responses. It requires `requirements.txt`, with no model download or GPU required.

For optional 4-bit QLoRA, install `bitsandbytes>=0.44,<1` on supported CUDA hardware and set `"quantize": true` in the configuration before preparing a run. Default LoRA uses the same unquantized base for scoring, training, and evaluation. Multi-GPU/distributed launches are outside the supported workflow.

## Data and frozen configuration

Provide UTF-8 JSONL with one verified arithmetic example per line. For example,

```json
{"expression":"(12 + 7) * 3","answer":"57","source":"your curated dataset and original example ID"}
```

Only integer constants from -100 to 100, parentheses, and `+ - * /` are supported, with 1–11 operations per expression. Answers are exact integers, finite decimals, or fractions. No arbitrary Python evaluation is used. Every answer is checked with rational arithmetic. A `skill` field is optional and checked if present. Questions are rendered as `Calculate exactly: <expression>`. Existing word problems need independent curation into this format. Their prose is not consumed by this runner.

If you have no curated real dataset, create an independent procedural reference distribution for a runnable arithmetic pilot,

```bash
python -m experiment1 make-reference --output reference.jsonl --count 1000
python -m experiment1 config > pilot.json
python -m experiment1 --run runs/pilot prepare --data reference.jsonl --config pilot.json
```

The procedural reference distribution is explicitly labeled in provenance. Using it operationalizes B1 as **procedural reference only**. It does not establish the proposal's claim about a mixture of human/observed real data. For that study, pass your curated real JSONL to `prepare` instead. At least 400 unique training rows are needed for the default matched B1 arm, after partitioning. Each in-distribution skill needs at least three examples.

Edit `pilot.json` before `prepare`. Defaults use 400 accepted candidates, 400 total training examples, exact 90/10 example mixtures, k=4 solver attempts, seeds 42/43/44, and 100 optimizer updates with batch size 1 and accumulation 8. No early stopping or selection uses test performance. `prepare` freezes seeded, per-skill train/dev/test partitions before generation. Division, including mixed expressions containing division, is reserved for transfer and excluded from training and generation. Provide division examples to enable this metric. Test and transfer text/labels are used only at evaluation, with fingerprints used for candidate exclusion.

Configuration, implementation source hash, and stage results are frozen within a run directory. Use a new directory to change a model, dataset, budget, rubric, or thresholds. Model references such as `main` are resolved to immutable Hugging Face commit hashes at first use and retained in `pins.json`. Preserve the entire run directory for reproducibility. Downloaded model caches also require disk space. Hugging Face access and any model license acceptance are your responsibility on the GPU machine.

## Generate, judge, and select

```bash
python -m experiment1 --run runs/pilot generate
python -m experiment1 --run runs/pilot export-judge
```

Generation is frozen prompt-based sampling. Every raw response, exclusion reason, accepted expression, provenance, and available token count is recorded. Exact and commutative duplicates are excluded against **all** real partitions and previously accepted candidates. This does not detect every algebraic equivalent or pretraining contamination. A finite generation-attempt budget prevents indefinite retrying. If insufficient valid, diverse candidates are produced, inspect `generation_progress.json` and create a new run with revised pre-registered settings.

`runs/pilot/judge_requests.jsonl` contains two separate frozen questions per candidate, plus the verified answer, target skill, and solver identity. Send these to your actual frozen Jev deployment. Save one JSONL response per candidate, preserving both exact prompt strings,

```json
{"id":"copy from request","model":"your actual Jev model ID","revision":"immutable deployment/version ID","validity_prompt":"copy exact validity_prompt","learnability_prompt":"copy exact learnability_prompt","validity":0.95,"learnability_level":3,"confidence":0.9}
```

`validity` and `confidence` must be finite probabilities in [0,1]. `learnability_level` must be an integer 0–4, normalized by dividing by four. Use the deployment's documented decision confidence, recording how it is derived in an extra field if needed. All candidates must be scored by the same frozen model revision. Extra fields such as provider request IDs, costs, and raw typed probability outputs are retained.

**Jev integration boundary.** The proposal's cited API documentation was inaccessible during implementation. There is no guessed vendor endpoint or substitute model presented as Jev. The implemented provider interface is a validated JSONL export/import exchange. A live Jev API call and its confidence semantics remain to be integrated/verified against your deployment. The real experiment requires actual Jev judgments. The demo's fixture judgments cannot be used for training.

```bash
python -m experiment1 --run runs/pilot import-judge --responses jev_responses.jsonl
python -m experiment1 --run runs/pilot score
python -m experiment1 --run runs/pilot select
```

The exact verifier vetoes malformed or incorrect examples before judging. Default eligibility requires V≥0.5 and confidence≥0.7. Low-confidence cases are excluded, never silently approved. The same shared candidate pool and per-skill quotas are used by all selection arms. Scoring uses k independently sampled responses from the initial solver, with an exact final-answer checker. The required response format is `#### <integer, decimal, or fraction>` on the final line. Missing, malformed, or incorrect final answers fail. Temperature, maximum tokens, prompts, responses, and seeds are logged.

## Training and evaluation

```bash
# Main comparison first.
python -m experiment1 --run runs/pilot train --arms B1 B2 B3 E1
python -m experiment1 --run runs/pilot evaluate --arms B0 B1 B2 B3 E1
python -m experiment1 --run runs/pilot analyze --arms B0 B1 B2 B3 E1
# Optional follow-up ablations use the same pool and budgets.
python -m experiment1 --run runs/pilot train --arms A_validity A_learnability
python -m experiment1 --run runs/pilot evaluate
python -m experiment1 --run runs/pilot analyze
```

| Arm | Training set and ranking |
| --- | --- |
| B0 | Initial solver, no training |
| B1 | 100% real/reference examples |
| B2 | 90/10, random eligible synthetic examples |
| B3 | 90/10, fixed difficulty score `4p(1-p)` |
| E1 | 90/10, proposed reward `V(1-p)L` |
| A_validity | 90/10, `V(1-p)` |
| A_learnability | 90/10, `(1-p)L`, retains exact verifier and confidence gate, removes V threshold |

B3 is a **SQLM-inspired difficulty-selection proxy**. Its fixed target is a 50% pass rate. All arms have the same per-skill quotas, so selection compares examples within skills. B1 uses the same shuffled real-data prefix as the mixed arms plus enough real examples to match their total example count. Each arm starts from the same immutable base checkpoint and seed, with fresh LoRA initialization and optimizer state. Models never train sequentially across arms.

Supervised loss masks prompt and padding tokens and learns exact answer completions. Examples are packed into fixed-length sequences, with the same optimizer updates, batch size, accumulation, and allocated token count across arms. Example mixtures are exactly 90/10 at dataset construction. Realized training presentations, useful answer tokens, and padding can differ because examples have different lengths. These counts are reported for comparison. This is an example-weighted pilot with matched allocated compute, and does not guarantee an exact 90/10 loss-token mixture. Packing permits attention to earlier training examples in a sequence. Test examples never enter these sequences.

Evaluation is greedy pass@1 with one completion per item and the same token budget across arms. It covers dev/test, unseen-operation transfer if supplied, common real-training and candidate-pool diagnostics, and a common E1-selected synthetic diagnostic set. Held-out sets are never used for early stopping, judge prompts, or reward calculation. Final-test checks should run after choices are frozen. Evaluation logs preserve each response and its failure category.

`report.json` holds accuracy by partition, skill, operation count and seed, seed means/standard deviations, E1 minus B1/B2 percentage-point changes with paired item-bootstrap 95% intervals, verifier yield/exclusions, skill entropy, available generation/scoring/evaluation token counts, training budgets, model hashes, and runtime versions. Compare diagnostic and test accuracy to inspect generalization gaps. A single seed has no seed standard deviation. Missing transfer examples produce no transfer comparison. Actual cloud/GPU and Jev monetary costs require your provider billing records. Output-token telemetry counts allocated generated sequence tokens, including any early-finish padding.

Candidate-level generation/scoring and item-level evaluation progress are checkpointed. Repeating completed commands reuses results. A failed training arm restarts from its base checkpoint and overwrites its incomplete adapter outputs, while completed arms are retained. Only one process can operate in a run directory. Run plain `python`, using one GPU. Atomic stage files include configuration/content hashes. They detect accidental stage-file edits and changes to the implementation but are not a security boundary.

## Independent judge audit

The built-in Brier diagnostic covers verifier-positive candidates only. To estimate false-positive rates, independently label an audit containing both valid and invalid cases and obtain frozen Jev judgments for those cases. Supply JSONL such as,

```json
{"id":"audit-1","validity":0.8,"valid_label":0,"label_source":"independent exact verifier and human reviewer"}
```

```bash
python -m experiment1 --run runs/pilot audit --labels audit_labels.jsonl
```

The audit reports Brier score, agreement, false-positive/negative rates, and reliability bins. Missing positive or negative classes produce a null rate. Optional paired fields `learnability` and `observed_dev_gain` report Pearson correlation. Only supply genuinely measured, independently matched development gains. The code does not manufacture per-question causal usefulness labels or train a judge. Experiments 2–4 are outside this implementation.

## Validation performed

The standard-library workflow demo and regression tests exercise exact checking, rejected unsafe expressions, split isolation, commutative deduplication, reward rankings, skill quotas, 90/10 mixtures, immutable inputs, and stage integrity. A tiny local Qwen integration test exercises real LoRA training, adapter persistence/reload, and k-sample inference on CPU. The full pretrained-model experiment, CUDA/QLoRA execution, and live Jev calls require validation on your rented infrastructure. No experimental accuracy gains are claimed.
