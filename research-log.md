# Research Log — MMCultureQA Task 2 (`qa_mena_en`)

## 2026-12-16 — Clean Repository Initialization for Molab RTX Pro 6000 (96GB) Automation

- **Context**: Transitioned from quota-constrained Kaggle T4x2 (~20h/week) to **`molab.marimo.io` (NVIDIA RTX Pro 6000 Blackwell 96GB VRAM)** with Google Drive and Hugging Face Hub artifact sync.
- **Architectural Decisions**:
  1. Initialized a clean, self-contained repository preserving full provenance and pinned SHAs for all existing public HF assets (`Qwen2.5-VL-3B-Instruct`, `QCRI/MMCQA-SemEval27`, adapters `E1` and `E3`, dev probes, pinned official scorer commit `a0a45bf4...`, `mmBERT-base` revision `c5955035...` Layer 17).
  2. Implemented a **Pull-Based Molab Queue Worker** (`molab/molab_worker.py` + `tools/queue_worker.py` + `molab/queue.json`) with mandatory Smoke Gates (`after`), per-item checkpointing for 12h session resilience, and automatic Google Drive / HF sync after every job.
  3. Built local analysis and submission tooling: `tools/report.py` (leaderboard + Worst-30), `tools/compare.py` (Paired Bootstrap 95% CI — Gate 2), `tools/eval_offline_mbr.py` (`mmBERT-base` Layer-17 MBR), and `tools/package_submission.py` (official `check_format.py` validation).
- **Next Steps**: Run Wave 0 (`W0-probe-env`, `W0-smoke-e3`, `W0-smoke-e1`) on `molab.marimo.io`, followed by Wave 1 full-dev evaluation of E3 and E1 (producing matched `per_sample_scores.csv` and candidate pools for Gate 2 comparison and offline `mmBERT-MBR`).

## 2026-12-16 — Wave 0 Molab Verification & Clean Halt Checkpoint

- **Hardware Probe (`20261216T153000Z_W0-probe-env`)**: Verified NVIDIA RTX PRO 6000 Blackwell Server Edition (94.97 GB VRAM), BF16 support, PyTorch `2.11.0+cu130`, and HF Hub artifact sync (`ndkhanhus27/mmcqa-2027-runs`).
- **Wave 0 Smoke Gates (`5` dev items, pinned official `mmBERT-base` Layer-17 scorer, 0 nonfinite, `Coverage=1.0`)**:
  - `20261216T153117Z_W0-smoke-e1`: `F1=0.877203` (`P=0.880235`, `R=0.875963`, `BLEU=30.7921`, `ROUGE-L=0.525195`, `5.28s`).
  - `20261216T153002Z_W0-smoke-e3`: `F1=0.845932` (`P=0.877784`, `R=0.818001`, `BLEU=26.4204`, `ROUGE-L=0.470591`, `30.85s`, `4/5 ok_tagged`, `1/5 ok_answer_only`, `0` token cutoffs).
- **Code & Queue Updates**: Added `ADAPTER_FROM_JOB` resolution and GPU `eval_mbr` mode (`src/vlm_runner.py`, `tools/run_job.py`, 28/28 unit tests passing), configured Wave 1 MBR + Wave 2 `Qwen2.5-VL-7B-Instruct` BF16 rsLoRA pipeline, and set `"halt": true` in `molab/queue.json` (commit `9bcd70e`) per user request to stop cleanly.
- **Finalization Audit**:
  - `tools/red_team_audit.py`: **3/4 PASS** (Gates 1, 2, 4 PASS; Gate 3 pending a `devtest` inference run for `submissions/best_checkpoint/prediction.zip`).
  - `tools/paper_tables.py`: Generated `paper/tables/main_results.tex`.
- **Current Verified Anchor**: Remains **E1** (`0.843533` BERTScore-F1 on full 1,000 dev items). To resume, remove `"halt": true` from `molab/queue.json` and push.

## 2026-12-17 — First Gate 2 Promotion: Single-Model `mmBERT-MBR` (`0.848340`, `+0.005329`, `p=0.0000`)

- **Matched E1 Baseline (`20261216T163525Z_W1-full-e1-anchor`, `w1`, `bs=32`)**: `F1=0.843011` (`P=0.849802`, `R=0.837969`, `BLEU=23.5424`, `ROUGE-L=0.465073`, `Cov=1.0`, ~4 min).
- **Promoted Anchor (`20261216T170349Z_W1-mbr-e1-only`, `w1`, `K=7` E1 candidates, `β=1.0`)**:
  - `BERTScore-F1 = 0.848340` (`P=0.857263`, `R=0.841283`, `BLEU=23.7360`, `ROUGE-L=0.475440`, `Cov=1.0`).
  - **Gate 2 Paired Bootstrap**: `Delta = +0.005329`, 95% CI `[+0.003606, +0.006979]`, `p = 0.0000`, Win/Loss/Tie `+376 / -211 / =413`, `<0.75` errors cut `36 → 26`.
- **Next Queued Matched Controls**:
  - `W1-mbr-e1-beta125` (`β=1.25` on `w1`, ~10s) to test closing the `P=0.8573 vs R=0.8413` gap.
  - `W2` (`Qwen2.5-VL-7B` BF16 rsLoRA + NEFTune + MBR on `w2`) → `W4` (`Qwen3-VL-8B-Instruct` BF16 rsLoRA + NEFTune + MBR on `w2`).
  - `W3` (`Qwen2.5-VL-32B-Instruct` BF16 rsLoRA + NEFTune + MBR on `w1`).

### Update (`17:55Z`) — `β=1.25` Refuted, `Qwen2.5-VL-32B` Smoke Passed, `7B` at 75% (`dev_loss=0.8178`)
- **`W1-mbr-e1-beta125` KILLED (FAIL Gate 2)**: `0.847492 → 0.847208` (`Delta = -0.000285`, 95% CI `[-0.000973, +0.000380]`, `p=0.78`). Exact `β=1.0` MBR confirmed Bayes-optimal for BERTScore-F1.
- **`W3-smoke-qwen32b-train` PASSED (`w1`)**: `Qwen2.5-VL-32B-Instruct` BF16 (`TRAIN_BATCH_SIZE=2`, `MAX_PIXELS=262144`) ran 0 OOM / 0 nonfinite (`95.05s`, `best_dev_loss=0.8393` at step 2). `W3-train-qwen32b-rslora` is now running on `w1`.
- **`W2-train-qwen7b-rslora` (`w2`)**: 75% complete (`468/625` steps), `dev_loss` dropped monotonically `0.8710 → 0.8457 → 0.8178`. Full dev eval (`W2-eval-qwen7b-rslora`) ETA ~`18:11Z`.

### Update (`18:15Z`) — Second Gate 2 Promotion: `Qwen2.5-VL-7B` Greedy → **`0.854514`** (`+0.011503` vs E1, `+0.006173` vs E1-MBR)
- **`W2-train-qwen7b-rslora` COMPLETED (`w2`)**: `dev_loss` converged smoothly `0.8710 → 0.8457 → 0.8178 → 0.8002` (best step 625/625).
- **`W2-eval-qwen7b-rslora` PROMOTED (`PASS Gate 2`)**: `BERTScore-F1 = 0.854514` (`P=0.8575`, `R=0.8531`, `BLEU=27.22`, `ROUGE-L=0.4938`, `Cov=1.0`), beating E1-MBR (`0.848340`) by `+0.006173` (95% CI `[+0.0034, +0.0093]`, `p=0.0000`) and E1 greedy (`0.843011`) by `+0.011503` (`p=0.0000`).
- **`W3-train-qwen32b-rslora` (`w1`)**: Already at 25% (`step 156/625`) with `dev_loss = 0.8247` (vs 7B's `0.8710` at step 156 — `-0.0464` lower loss!). ETA for full 32B epoch ~`19:25Z`.
- **Running Now**: `W2-sample-qwen7b-mbr` → `W2-mbr-qwen7b-only` → `W2-mbr-qwen7b-e1` on `w2`; `W3-train-qwen32b-rslora` on `w1`.

### Update (`18:38Z`) — Third Gate 2 Promotion: `W2-mbr-qwen7b-only` → **`0.858693`** (`+0.015682` vs E1) & `Qwen3-VL-8B` Smoke Pass (`0.8093`)
- **`W2-mbr-qwen7b-only` PROMOTED (`PASS Gate 2`)**: `BERTScore-F1 = 0.858693` (`P=0.8642`, `R=0.8548`, `BLEU=27.56`, `ROUGE-L=0.5045`, `Cov=1.0`), beating 7B greedy (`0.854514`) by `+0.004179` (95% CI `[+0.002643, +0.005680]`, `p=0.0000`) and cutting `<0.75` severe errors to `15` (down 58% from E1's `36`; floor F1=`0.7300`).
- **`W4-smoke-qwen3vl8b-train` PASSED (`w2`)**: `Qwen3-VL-8B-Instruct` BF16 (`62.67s`, 0 OOM, `best_dev_loss=0.8093` at step 2 — lowest step-2 loss of any backbone so far!). `W4-train-qwen3vl8b-rslora` is now live on `w2`.
- **Cross-Worker Queue Fix**: Updated `W2-mbr-qwen7b-e1`, `W3-mbr-32b-7b-e1`, and added `W4-mbr-qwen3vl8b-only` + `W4-mbr-qwen3vl8b-qwen7b-e1` so each worker resolves cross-worker candidate pools directly from HF Hub without local `worker_state.json` deadlocks.

### Update (`19:52Z`) — `Qwen2.5-VL-32B` Greedy Hits `0.857093` (Best Greedy, `BLEU=28.12`, `ROUGE-L=0.5056`, `>=0.90: 221`)
- **`W3-eval-qwen32b-rslora` (`w1`)**: `BERTScore-F1 = 0.857093` (`P=0.8613`, `R=0.8544`, `BLEU=28.1242`, `ROUGE-L=0.505550`, `Cov=1.0`, `>=0.90: 221`), beating 7B greedy (`0.854514`) by `+0.002580` (`p=0.0315`) even at lower resolution (`262k` vs `401k` px). Does not replace 7B-MBR (`0.858693`) yet; high complementarity (`+441/-521` vs 7B-MBR) predicts a major boost from `W3-mbr-qwen32b-only` and `W3-mbr-32b-7b-e1` (currently sampling on `w1`).
- Added `W3-mbr-qwen32b-only` (10s single-model 32B MBR ablation) before `W3-mbr-32b-7b-e1` on `w1`.

### Update (`21:33Z`) — Fourth Gate 2 Promotion: `W3-mbr-32b-7b-e1` → **`0.866690`** (`+0.0237` vs E1) & `Qwen3-VL-8B` Greedy → **`0.864283`** (`30.35` BLEU!)
- **`W3-mbr-32b-7b-e1` PROMOTED (`PASS Gate 2`)**: `BERTScore-F1 = 0.866690` (`P=0.8752`, `R=0.8598`, `BLEU=29.34`, `ROUGE-L=0.5271`, `Cov=1.0`), beating 7B-MBR (`0.858693`) by `+0.007997` (95% CI `[+0.006068, +0.009926]`, `p=0.0000`). Severe `<0.75` errors cut **72%** (`36 → 10`); `>=0.90` answers jumped **84%** (`141 → 259`).
- **`W4-eval-qwen3vl8b-rslora` (`w2`, greedy)**: `BERTScore-F1 = 0.864283` (`BLEU=30.35`, `ROUGE-L=0.5236`, `best_dev_loss=0.7239` at step 625) — strongest single model by far, beating even `Qwen2.5-VL-32B` MBR (`0.860898`)!
- **`W5-smoke-qwen3vl32b-train` PASSED (`w1`)**: `Qwen3-VL-32B-Instruct` BF16 (`116s`, 0 OOM, `best_dev_loss=0.8294`). `W5-train-qwen3vl32b-rslora` is now live on `w1`.
- **Next Queued**: `W4-mbr-4models` (`w2`, combining Qwen3-8B + Qwen2.5-32B + Qwen2.5-7B + E1), `W4b-train-qwen3vl8b-2ep-seed1337` (`w2`, 2-epoch cosine since 1ep loss was still dropping at `0.7239`), and `W5-mbr-5models-grand` (`w1`, all 5 models!).

### Update (`01:10Z`) — Fifth Gate 2 Promotion: `W4-mbr-4models` → **`0.873162`** (`+0.030151` vs E1, `BLEU=31.63`, `ROUGE-L=0.5445`!)
- **`W4-mbr-qwen3vl8b-only`**: `0.868270` (`+0.003987` vs Qwen3-VL-8B greedy `0.864283`, 95% CI `[+0.002547, +0.005434]`, `p=0.0000`).
- **`W4-mbr-qwen3vl8b-qwen7b-e1`**: `0.871601` (`BLEU=31.36`, `ROUGE-L=0.5385`).
- **`W4-mbr-4models` PROMOTED (`PASS Gate 2`)**: **`BERTScore-F1 = 0.873162`** (`P=0.8820`, `R=0.8660`, `BLEU=31.6304`, `ROUGE-L=0.544461`, `Cov=1.0`), beating `W3-mbr-32b-7b-e1` (`0.866690`) by **`+0.006472`** (95% CI `[+0.004758, +0.008279]`, `p=0.0000`, `+437 / -243 / =320`). Severe `<0.75` errors dropped **83%** (`36 → 6`, floor `0.7325`); `>=0.90` near-exact answers more than doubled (`141 → 305`).
- **In-Flight Training**: `W5-train-qwen3vl32b-rslora` (`w1`) hit **`dev_loss = 0.7235` at just step 156 (25%)** (beating Qwen3-VL-8B's final step-625 loss `0.7239`!). `W4b-train-qwen3vl8b-2ep-seed1337` (`w2`) completed epoch 1 (`dev_loss = 0.7350`).

### Update (`04:30Z`) — Single-Model Constraint Pivot, `Qwen3-VL-32B` (`0.864239` @ `262k px`), Gated RAG & `mmBERT-SimPO`
- **Strict Single-Model Inference Enforced**: Disabled all future multi-model MBR & InternVL3 jobs; kept `W4-mbr-4models` (`0.873162`) / `W4b-mbr-5models` (`0.873315`) as offline reference/teacher ceilings only.
- **`W5-eval-qwen3vl32b-rslora` (`w1`, `262k px`, greedy)**: `BERTScore-F1 = 0.864239` (`P=0.8711`, `R=0.8590`, `BLEU=30.29`, `ROUGE-L=0.5240`, `>=0.90: 252`), tying `Qwen3-VL-8B` @ `401k px` (`0.864283`, `p=0.513`). Worst-20 forensics revealed fine Arabic OCR errors (`#01` book cover, `#15` aircraft livery) caused by lower `262k px` resolution → `W5b-eval-qwen3vl32b-hires401k` queued on `w1` right after `W5-mbr-qwen3vl32b-only`.
- **Implemented & Queued on `w2`**:
  1. Zero-overhead **`Iso-C` & `TIES`** adapter merging (`W6-merge/eval-qwen3vl8b-isoc-v1`, `ties-v1`, `3seed-isoc`).
  2. Zero-leakage **Gated Cultural RAG** (`RAG_FROM_TRAIN=true`, `min_word_bm25=12.0`, `W6b-eval-qwen3vl8b-gated-rag`).
  3. Zero-overhead **`mmBERT`-aligned `SimPO`** (`MODE: "train_simpo"`, `W7-smoke/train/eval-qwen3vl8b-simpo`, 1,200 `train`-only on-policy hard negatives scored by exact `mmBERT` Layer-17 F1).


## 2026-12-17 05:45Z — Wave 5b Hi-Res `Qwen3-VL-32B` (`401k px`) Eval & Hard Stop Tracking
- **Pulled `20261217T050421Z_W5b-eval-qwen3vl32b-hires401k`**: **`0.866839`** (`P=0.873437`, `R=0.861879`, `BLEU=30.8048`, `ROUGE-L=0.530301`, `Cov=1.0000`).
- **Matched-Control Resolution Ablation (`32B 262k -> 401k`)**: **PASS Gate 2** (`+0.002600`, 95% CI `[+0.000711, +0.004253]`, `p=0.0045`).
- **Vs Single-Model Greedy Anchor (`Q3-8B` `0.864283`)**: `+0.002556`, 95% CI `[-0.000038, +0.005105]`, `p=0.0265` (narrowly **FAIL Gate 2** by `0.000038`; Hard-Stop counter = `1/3` consecutive failures).
- **Next**: Waiting on `w1` (`W5-sample-qwen3vl32b-mbr` @ `401k px` → `W5-mbr-qwen3vl32b-only`) and `w2` (`W6` Iso-C/TIES merges, `W6b` Gated RAG, `W7` SimPO).


## 2026-12-17 06:45Z — Wave 6a `Iso-C` Merge Eval (FAIL Gate 2; Hard-Stop Counter = `2/3`)
- **Pulled `20261217T062252Z_W6-eval-qwen3vl8b-isoc-v1`**: **`0.860470`** (`P=0.862504`, `R=0.860296`, `BLEU=29.6982`, `ROUGE-L=0.514181`, `Cov=1.0000`).
- **Gate 2 vs `W4-eval-qwen3vl8b-rslora` (`0.864283`)**: **FAIL Gate 2** (`Delta -0.003812`, 95% CI `[-0.006078, -0.001733]`, `p=1.0000`).
- **Hard-Stop Counter**: **`2 / 3`** consecutive Gate-2 failures. Next pull in 15 min for `W5-mbr-qwen3vl32b-only` (`w1`, `401k px` single-model MBR).


## 2026-12-17 07:38Z — Automatic Finalization Complete (`halt: true`, `4/4 PASS`, `format OK`)
- **Pulled `20261217T065048Z_W5-mbr-qwen3vl32b-only`**: **`0.870343`** (`P=0.878046`, `R=0.864290`, `BLEU=31.4958`, `ROUGE-L=0.537657`, `Cov=1.0000`) — PASS Gate 2 vs `32B` greedy (`+0.003504`, `p=0.0000`) and vs `8B` greedy (`+0.006060`, `p=0.0000`), narrowly missed apples-to-apples `ci_low > 0` vs `8B` MBR (`CI [-0.000280, +0.004521]`, `p=0.0430`), triggering Hard-Stop Rule 2 (`3/3`).
- **Final `submit_devtest`**: Executed `20261217T070855Z_W9-submit-devtest-qwen3vl32b-hires401k` (`1,000` items, `0` empty, `763.2s`), halted both Molab workers (`halt: true` pushed at `f9e158e`).
- **Submission Verification**: `submissions/best_checkpoint/prediction.zip` (`format OK`, `1000/1000` exact ID match, SHA-256 `0e9b9147f60071d398bee874535f22edd3747f2877ab8bc61026bf9c287130e0`).
- **Red-Team Audit & Paper Tables**: `tools/red_team_audit.py` -> **4/4 PASS** (`60` manifests); generated `paper/tables/main_results.tex` and `paper/tables/country_breakdown.tex`.


## 2026-12-17 18:04Z — Policy Switch to `orchestration_multi_vlm` & W11 Orchestration Wave
- **Pulled `20261217T102105Z_W8a-eval-qwen3vl32b-hires784k`**: **`0.868156`** (`P=0.874287`, `R=0.863818`, `BLEU=31.4717`, `ROUGE-L=0.534468`, `Cov=1.0000`). Vs `W5b` `401k` (`0.866839`): `+0.001318`, 95% CI `[-0.000394, +0.003137]`, `p=0.0665`.
- **Policy Update**: Switched `research-state.yaml` to `orchestration_multi_vlm`; promoted `W4-mbr-4models` (`0.873162`) as active anchor to beat. Kept `W8a`, `W8b`, `W9a`, `W10` active in `molab/queue.json` and appended **W11 Orchestration Wave** (`W11a-mbr-5models-with-qwen3vl32b`, `W11b-mbr-orchestrated-specialists`, `W11c-smoke/eval-qwen3vl32b-ocr-wikirag-hires`, `W11d-mbr-grand-orchestration`).


## 2026-12-17 11:38Z — Pulled `W8b-eval-qwen3vl32b-gated-ocr` (`0.866057`)
- **Result**: `0.866057` (`BLEU=30.8728`, `ROUGE-L=0.528899`, `Cov=1.0000`); vs `W5b` (`0.866839`): `-0.000782` (`[-0.001929, +0.000413]`, `p=0.9055`). `W8b` recovered difficult Arabic protest/book text in `58` injected items and feeds into `W11b`/`W11d`.
- **Next**: Waiting on `w1` (`W10-smoke/eval-qwen3vl32b-visual-wikirag` → `W11a`..`W11d`) and `w2` (`W9a` SimPO). Scheduling 20-min check.


## 2026-12-17 12:22Z — W11a (`0.875891`) & W11b (`0.876238`) Both PASS Gate 2 vs `W4-mbr-4models` (`0.873162`)
- **Pulled `W11a` (`0.875891`)**: PASS Gate 2 vs `W4-mbr-4models` (`+0.002729`, `95% CI [+0.001088, +0.004342]`, `p=0.0010`).
- **Pulled `W11b` (`0.876238`)**: **PROMOTED** to `current_best_anchor` (`+0.003076` vs `0.873162`, `95% CI [+0.001374, +0.004707]`, `p=0.0000`; `BLEU=32.4114`, `ROUGE-L=0.550483`, `Cov=1.0000`).
- **Pulled `W11c-smoke`** (`N=10`): `0.887314` (`BLEU=40.92`, `ROUGE-L=0.6223`).
- **Next**: Waiting 25 min for `W11c-eval-qwen3vl32b-ocr-wikirag-hires` and `W11d-mbr-grand-orchestration` before planning the winning `devtest` orchestration submission.


## 2026-12-17 12:25Z — Policy Update: Strict Low-Latency Cap (`<= 2` VLM Models, Prefer `1` VLM)
- **Constraint Switch**: Updated `research-state.yaml` to `low_latency_max2_vlm`. Disabled 4–5 model ensembles (`W11a`, `W11b`, `W11d`) in `molab/queue.json` (kept `W4-mbr-4models` `0.873162` & `W11b` `0.876238` as offline references only).
- **Low-Latency W11 Plan**: Kept `W11c` (`1-VLM Qwen3-VL-32B 786k + Gated Self-OCR`) and `W9a` (`SimPO`), and appended `W11e-mbr-1vlm-qwen3vl32b-specialists` (`1 VLM` only vs `0.870343`) and `W11f-mbr-2vlm-qwen3-32b-8b` (`2 VLMs` `32B + 8B` vs `0.870343`).


## 2026-12-17 12:58Z — Low-Latency W11c (`0.868662`) & W11f 2-VLM (`0.873811`) PASS Gate 2!
- **Pulled `W11c-eval`** (`1 VLM` Greedy `786k px + Gated Self-OCR`): **`0.868662`** (`BLEU=31.6833`, `ROUGE-L=0.536239`) — **PASS Gate 2** vs `W5b` (`+0.001823`, `[+0.000010, +0.003682]`, `p=0.0250`).
- **Pulled `W11e` (`1 VLM` MBR)**: `0.870119` (vs `W5-mbr` `0.870343`, `-0.000223`, `p=0.6890`).
- **Pulled `W11f` (`2 VLMs`: `Qwen3-VL-32B` + `Qwen3-VL-8B` MBR)**: **`0.873811`** (`BLEU=32.1805`, `ROUGE-L=0.545347`) — **PROMOTED** (`+0.003469` vs `0.870343`, **PASS Gate 2** `[+0.002252, +0.004778]`, `p=0.0000`; also beats retired 4-model `0.873162`).
- **Next**: Planning streamlined `devtest` submission for `W11f` (or `W11c`) + Auto-Finalization (`halt: true`, `package_submission.py`, `red_team_audit.py`, `paper_tables.py`).


## 2026-12-17 14:02Z — Policy Update: Strict 1-Model (`Qwen3-VL-32B` ONLY) & Parallel W10 + W9a
- **Policy Revert (`strict_single_model_32b`)**: Cancelled 2-VLM `W11-devtest-*` pipeline, retired `W11f` (`0.873811`) to offline reference, and locked **`W11c-eval-qwen3vl32b-ocr-wikirag-hires` (`0.868662`)** as our 1-model greedy baseline to beat (Wave Cap W12, Global Early Stop on 3 consecutive Gate-2 fails vs `0.868662`).
- **Speed & Reliability Fix (`src/visual_rag.py`)**: Replaced 154 sequential REST calls with batched MediaWiki Action API (`4` requests total), added `0.15s` pacing + HTTP 429 retry-once backoff on thumbnails, and explicit `pixel_values` dtype casting in SigLIP feature extraction.
- **Re-enabled W10 (`w1`) + W9a (`w2`)**: Matched-control ablations on top of `W11c` (`786k px + Gated Self-OCR`).


## 2026-12-17 14:28Z — Final Architecture Lock: Strict 1-Model, 1-Pass Unified Greedy (`W8a` `0.868156`)
- **Architecture Lock (`strict_1model_1pass_greedy`)**: Dropped RAG (`W10b-*`, `configs/mena_wiki_categories.json`), MBR, and 2-pass OCR branching (`W11c` `0.868662` retired to reference). Locked **`W8a-eval-qwen3vl32b-hires784k` (`0.868156`, pure 1-pass greedy @ `786k px`)** as baseline to beat.
- **Implemented `mDPO` Visual Preference (`src/vlm_runner.py`)**: Added `_corrupt_image_for_mdpo` (25% downscale + Gaussian blur r=3.0) + `compute_mdpo_total_loss` (`MDPO_VISUAL_WEIGHT=0.5`) inside `run_train_simpo` (`train`-only, zero dev leakage, `0%` inference latency overhead).
- **Parallel Queue**: `w2` runs **`W9a` (`mmBERT`-SimPO)**; `w1` runs **`W10-mdpo-hires` (`mDPO` visual + text preference @ `589k px`)**, both evaluated via identical 1-pass greedy @ `786k px`. Conditional `W12` merge ONLY if both pass Gate 2 vs `0.868156`.


## 2026-12-17 19:00Z — `W9a-v3` (`0.865473`) & `W10-v3` (`0.866078`) Evaluated -> Global Early Stop & Final 1-Pass `devtest` Queue
- **Bug Fix & Resumed Training (`95f8a5e`)**: Fixed `_generate_batch` 3-tuple signature mismatch in `run_train_simpo` Phase 1 and sliced answer-only logits before FP32 cast in `_seq_avg_logp` (`36 passed`). Re-queued `W9a-v3-*` (`w2`) and `W10-v3-*` (`w1`); both Smoke Gates passed with 0 OOM and finite loss.
- **`W9a-v3-eval-qwen3vl32b-simpo` (`20261217T175659Z_W9a-v3-eval-qwen3vl32b-simpo`)**: **`0.865473`** (`P=0.865254`, `R=0.867301`, `BLEU=31.2088`, `ROUGE-L=0.526453`, `Cov=1.0000`). **FAIL Gate 2** vs `W8a` (`0.868156`): `Delta -0.002683`, 95% CI `[-0.004559, -0.000786]`, `p=0.9980`, Harm `20.60%` (`P: -0.009033`, `R: +0.003483`).
- **`W10-v3-eval-mdpo-hires` (`20261217T181739Z_W10-v3-eval-mdpo-hires`)**: **`0.866078`** (`P=0.869787`, `R=0.863939`, `BLEU=30.8273`, `ROUGE-L=0.527997`, `Cov=1.0000`). **FAIL Gate 2** vs `W8a` (`0.868156`): `Delta -0.002079`, 95% CI `[-0.004104, +0.000015]`, `p=0.9735`, Harm `19.10%`. Beat text-only `W9a-v3` by `+0.000605` (`P: +0.004534`).
- **Decision**: **SKIP `W12`** merge and trigger **Global Early Stop**, retaining **`W8a-eval-qwen3vl32b-hires784k` (`0.868156`, `W5-train-qwen3vl32b-rslora` @ `786k px`)** as final 1-pass champion.
- **Next**: Queue `W12-submit-devtest-final-1pass` (`w1`, `786432 px`, pure 1-pass greedy, `GATED_SELF_OCR=false`, `VISUAL_WIKI_RAG=false`), then finalize submission zip, `halt: true`, `red_team_audit.py`, and `paper_tables.py`.


## 2026-12-17 19:36Z — Final Auto-Finalization Complete (`format OK`, `4/4 PASS`, `halt: true`)
- **Final `submit_devtest`**: Completed `20261217T185954Z_W12-submit-devtest-final-1pass` (`1,000` `devtest` items @ `MAX_PIXELS=786432`, 1-pass greedy `Qwen3-VL-32B` + `W5` rsLoRA, `0` empty answers, `elapsed_s=1324.5s`).
- **Halted Molab Workers**: Pushed `"halt": true` in `molab/queue.json` (`4133bb7`).
- **Submission Verified**: Packaged `submissions/best_checkpoint/prediction.zip` (`1000/1000` exact ID match against `devtest_en.parquet`, `0` empty, official `check_format.py`: `format OK`, SHA-256 `d38a24fa3fa9e7ddfd53299b56fa954748f4245df01cf2ca97d05c31a05050e7`).
- **Red-Team Audit & Paper Tables**: `python tools/red_team_audit.py` -> **4/4 PASS** (`97` manifests audited, `0` issues, `runs/RED_TEAM_AUDIT_REPORT.md`); `python tools/paper_tables.py` updated `paper/tables/main_results.tex`.
