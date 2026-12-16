# MMCultureQA Workspace Constitution — SemEval-2027 Task 6 (Task 2 Textual · `qa_mena_en`)

## 1. Hard Competition Rules & Ranking Objective

- **Task**: SemEval-2027 Task 6 (**MMCultureQA**), **Task 2: Textual Visual QA**, track **`qa_mena_en`** (Image + English written question -> short, open-ended English answer).
- **Official Dataset**: `QCRI/MMCQA-SemEval27` (pinned revision in `configs/hf_assets.json`):
  - `train`: `10,000` items (`qa/mena/train_en.parquet` + `archives/images_mena_train.zip`)
  - `dev`: `1,000` items (`qa/mena/dev_en.parquet` + `archives/images_mena_dev.zip`) — **sole split for model/prompt/hyperparameter/MBR selection and error forensics**.
  - `devtest`: `1,000` items (unlabeled) — **EvalAI Dev-test leaderboard** (open until **2027-01-09**).
  - `test`: **2027-01-10 to 2027-01-31** — run locked Finalist configurations only.
- **Official Ranking Metric** (pinned scorer commit `a0a45bf4f1f007b918e8238aeb41a7aac25c3d2b`):
  - **Primary Ranking**: **BERTScore-F1** using `jhu-clsp/mmBERT-base` (revision `c5955035435e2bf121cde7f3c8863ef52ff35d82`, Layer `17`, `idf=False`, `rescale_with_baseline=False`, `max_length=512`).
  - **Auxiliary**: `BERTScore-P`, `BERTScore-R`, `BLEU` (`sacrebleu`, `flores200`), `ROUGE-L` (Unicode word tokenizer), `Coverage` (empty answer scores `0.0`).
- **Model & Inference Rules**:
  - **Open-weight models mandatory at inference**: Every model invoked during inference (local or hosted API) must have publicly released weights.
  - **Closed models (GPT/Gemini/Claude)**: Allowed ONLY *before inference* for data augmentation or external knowledge preparation on **training data**. Strictly forbidden on `devtest` / `test` inputs (including precomputed features).
  - **Permitted & encouraged under open-weight rules**:
    1. Fine-tuning / LoRA / DoRA / rsLoRA / preference tuning (DPO/SimPO/GRPO) / weight merging.
    2. **Multi-model ensembles & reranking** across open-weight VLMs.
    3. **Test-time compute**: **Minimum Bayes Risk (`mmBERT-MBR`)**, **Test-Time Augmentation (TTA)** (meaning-preserving image transforms / question paraphrases), **Self-Consistency**, **CoT / Self-Refinement**, **Unsupervised TTA**.
    4. **Public external data & retrieval** (including original OASIS, Wikipedia/Wikidata, reverse image search) with **zero evaluation data leakage**.
- **Verified Current Anchor**:
  - **E1 (`Qwen2.5-VL-3B-Instruct` + LoRA `e1-epoch1-v1`)**: Full Dev `1,000` items = **`0.843533` BERTScore-F1** (`BLEU=27.6193`, `ROUGE-L=0.465898`, `Coverage=1.0`).
- **Mandatory System Description Paper**: ACL style, max 4 main content pages, single-blind, mandatory OASIS citation (`alam2025everydaymmqa`).

## 2. Infrastructure & Operating Conventions (`molab.marimo.io` RTX Pro 6000 96GB)

- **Primary Compute**: `molab.marimo.io` (NVIDIA RTX Pro 6000 Blackwell 96GB VRAM, up to 12h/session, 90-minute idle timeout, Internet ON). Respect fair-use policies.
- **Mandatory Artifact Sync (Prevent Ephemeral Loss)**:
  - `molab` containers wipe scratch/cache directories on teardown.
  - Every completed job must immediately sync artifacts (`scores.json`, `predictions.jsonl`, `raw_predictions.jsonl`, `per_sample_scores.csv`, `review.html`, `run_manifest.json`, and trained adapters) to **Google Drive** (`GDRIVE_SYNC_DIR` / `RCLONE_REMOTE`) and/or **Hugging Face Hub** (`HF_RESULTS_REPO`).
- **Security & Git Hygiene**:
  - Never write tokens (`HF_TOKEN`, `GITHUB_TOKEN`, Drive credentials) into code, Markdown, JSON manifests, logs, or outputs.
  - Never commit heavy files (`.zip`, `.parquet`, `.safetensors`, images). Commit code, configs, lightweight manifests, `research-state.yaml`, `findings.md`, `research-log.md`.
- **VLM Numerical Safety**:
  - When reproducing/evaluating **E1/E3 (`Qwen2.5-VL-3B-Instruct`)**: keep `precision_mode = "fp16_fp32_vision"` (FP16 decoder + FP32 vision encoder & patch merger outside autocast + nonfinite check) to match training conditions and prevent `!!!!` collapse.
  - When running/training new VLMs on **RTX Pro 6000 (Blackwell 96GB)**: use `precision_mode = "bf16"` (with nonfinite guards).
  - **NEVER** load branch `main` of `ndkhanhus27/mmcultureqa-qwen2.5-vl-3b-lora`; always pass the pinned `revision` from `configs/hf_assets.json`. **NEVER** stack E1 and E3 (E3 resumed from E1, so load `base + E3` only).

## 3. Five Mandatory Evidence Gates

1. **Gate 1 — Full Traceability**: Every reported score maps 1-to-1 to a `run_dir` in `runs/` containing `run_manifest.json`, `prompt.json`, `scores.json`, `per_sample_scores.csv`, pinned revisions, and official scorer output. Never report a 100-item probe mean as a full 1,000-item dev score.
2. **Gate 2 — Paired Bootstrap 95% CI**: Promote a candidate to `current_best_anchor` ONLY when `python tools/compare.py <anchor_run> <candidate_run>` yields a strictly positive 95% CI (`ci_low > 0`) on the exact same `1,000` dev IDs, with controlled `harm_rate` and `Coverage == 1.0`.
3. **Gate 3 — Zero Leakage**: Never train on `dev`; never use `devtest` or `test` for prompt selection, threshold tuning, data filtering, or retrieval.
4. **Gate 4 — Smoke Gate Before Full Run**: Every new full job in `molab/queue.json` must depend via `"after": ["<smoke_id>"]` on a `smoke` job (`5` or `20` dev items) verifying: no OOM, `0` nonfinite outputs, `Coverage == 1.0`, and runtime within the 12h session ceiling.
5. **Gate 5 — Always-Shippable Checkpoint**: Whenever a new `best_anchor` passes Gate 2, generate and validate `submissions/best_checkpoint/prediction.zip` via `tools/package_submission.py` (running official `external/official_scorer/check_format.py` against all `1,000` `devtest_en.parquet` IDs).

## 4. Standard Workspace Commands

```powershell
# 1. Run local CPU unit tests
python -m pytest tests -v

# 2. Check queue status and dry-run plan
python tools/queue_worker.py --status
python tools/queue_worker.py --dry-run

# 3. Run a single job (local or inside Molab container)
python tools/run_job.py --job W0-probe-env

# 4. View leaderboard and detailed error report (with Worst-30)
python tools/report.py --leaderboard
python tools/report.py --run runs/<run_id>

# 5. Run Paired Bootstrap 95% CI comparison (Gate 2)
python tools/compare.py runs/<anchor_run> runs/<candidate_run>

# 6. Run offline mmBERT-MBR over one or more candidates.jsonl files
python tools/eval_offline_mbr.py --candidates runs/runA/candidates.jsonl runs/runB/candidates.jsonl --gold <dev.parquet> --out runs/mbr_exp

# 7. Package and validate EvalAI submission
python tools/package_submission.py --pred runs/<run_id>/predictions.jsonl --ids <devtest_en.parquet> --out submissions/best_checkpoint
```
