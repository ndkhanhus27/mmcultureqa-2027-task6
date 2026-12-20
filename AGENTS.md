# MMCultureQA Workspace Constitution — SemEval-2027 Task 6 (Task 2 Textual · `qa_mena_en`)

> Powered by **16 curated skills from `Orchestra-Research/AI-Research-SKILLs`** + project-specific **`mmcqa-molab-sprint`**.

## 1. Hard Competition Rules & Ranking Objective

- **Task**: SemEval-2027 Task 6 (**MMCultureQA**), **Task 2: Textual Visual QA**, track **`qa_mena_en`** (Image + English written question -> short, open-ended English answer; gold mean ~`25.2` words).
- **Official Dataset**: `QCRI/MMCQA-SemEval27` (pinned revision in `configs/hf_assets.json`):
  - `train`: `10,000` items (`qa/mena/train_en.parquet` + `archives/images_mena_train.zip`)
  - `dev`: `1,000` items (`qa/mena/dev_en.parquet` + `archives/images_mena_dev.zip`) — **sole split for model/prompt/hyperparameter/MBR selection and error forensics**.
  - `devtest`: `1,000` items (unlabeled) — **EvalAI Dev-test leaderboard** (open until **2027-01-09**).
  - `test`: **2027-01-10 to 2027-01-31** — run locked Finalist configurations only.
- **Official Ranking Metric** (pinned scorer commit `a0a45bf4f1f007b918e8238aeb41a7aac25c3d2b`):
  - **Primary Ranking**: **BERTScore-F1** using `jhu-clsp/mmBERT-base` (revision `c5955035435e2bf121cde7f3c8863ef52ff35d82`, Layer `17`, `idf=False`, `rescale_with_baseline=False`, `max_length=512`).
  - **Auxiliary**: `BERTScore-P`, `BERTScore-R`, `BLEU` (`sacrebleu`, `flores200`), `ROUGE-L` (Unicode word tokenizer), `Coverage` (empty answer scores `0.0`).
- **Open-Weight & Zero-Leakage Rules**:
  - Every model invoked at inference MUST have publicly released weights.
  - Closed models (GPT/Gemini/Claude) are strictly forbidden on `devtest` / `test` inputs (including precomputed features).
  - Never train on `dev`; never use `devtest` / `test` for training, prompt selection, threshold tuning, data filtering, or retrieval indexing.
- **Mandatory System Description Paper**: ACL style, max 4 main content pages, single-blind, mandatory OASIS citation (`alam2025everydaymmqa`).

## 2. Locked Project Architecture — Tier 2 (`single_model_smart_compute`)

- **Inference Cap**: Strictly **1 single open-weight VLM checkpoint** loaded at inference (currently `Qwen/Qwen3-VL-32B-Instruct` BF16 + single LoRA/merged adapter).
- **Permitted Smart Test-Time Compute (1-Model Only)**:
  1. Single-model **`mmBERT-MBR`** (e.g., 5–8 candidates generated via **`vLLM`** or batched sampling/TTA from the same checkpoint).
  2. **Selective 2-pass OCR / Cultural RAG** gated to **`<= 15%`** hardest/text-heavy items, only if Precision is preserved.
- **Permitted Training-Time Methods (0% Inference Overhead)**:
  - **Knowledge Distillation** on `train` from offline multi-VLM teacher ensembles (e.g., `W11b` `0.876238`, zero dev/devtest leakage).
  - **Online RL (`GRPO` / `TRL`)** with exact `mmBERT-base` Layer-17 F1 reward.
  - **PEFT (`rsLoRA` / `DoRA`)**, data curation, and same-architecture **adapter merging** (Linear / TIES / DARE / SLERP).
- **Verified Benchmarks (`N=1,000` Dev, `Coverage=1.0`)**:
  - **Active Tier-2 Anchor to Beat**: **`W5-mbr-qwen3vl32b-only` = `0.870343` BERTScore-F1** (`P=0.878046 / R=0.864290`, `BLEU=31.4958`, `ROUGE-L=0.537657`).
  - **1-Pass Greedy Reference**: `W8a-eval-qwen3vl32b-hires784k` = `0.868156` (`786k px`, packaged in `submissions/best_checkpoint/prediction.zip`).
  - **Offline Multi-VLM Teacher References (never deploy directly under Tier 2)**: `W11b` 5-model MBR (`0.876238`), `W11f` 2-model MBR (`0.873811`).
  - **Legacy Baseline Reference**: `W1-full-e1-anchor` (`Qwen2.5-VL-3B` E1) = `0.843011` *(if reproducing E1, keep `precision_mode="fp16_fp32_vision"` and pinned revision from `configs/hf_assets.json`; never load floating `main`)*.
- **Tier-2 Target**: **`>= 0.8745` BERTScore-F1** on full 1,000 `dev` with **PASS Gate 2** vs `0.870343`.

## 3. GPU, Budget & Stopping Guardrails (`molab.marimo.io` RTX Pro 6000 96GB)

- **Compute**: 2 parallel Molab RTX Pro 6000 Blackwell (96GB VRAM) workers (`w1`, `w2`), `max_session_hours: 11.2`, 90-minute idle timeout. Prefer **`vLLM`** for fast batched inference/sampling when supported.
- **Per-Job & Sprint Caps**:
  - Single job runtime: **`<= 3.5–4.0h`** (longer jobs must save periodic checkpoints + `SYNC_ON_BEST`).
  - Smoke Gate (`5–20` items, `< 3 min`, VRAM peak `< 88GB / 96GB`, `0 OOM`, `0 nonfinite`, `Coverage == 1.0`) required before every full job.
  - Sprint Budget Cap: max **`4` Full-Dev Evals (`1,000` items)** and max **`6–8h` wall-clock** per sprint before mandatory human review.
- **Per-Axis Kill Rule (Kill 1 Direction Immediately)**:
  1. **2 consecutive Gate-2 failures** (`ci_low <= 0`) on the same technical axis, OR
  2. **Precision collapse / high Harm**: `Delta BERTScore-P < -0.004` OR `Harm rate (drop > 0.02) > 18%`, OR
  3. **2 repeated Smoke Gate OOM/infra failures** (stop, fix code + add unit test locally first).
- **Global Stop & Auto-Finalize Rule (Stop Entire Sprint)**:
  1. **3 consecutive Full-Dev Gate-2 failures** across axes, OR marginal gain `< +0.0010` F1 after `> 4h` GPU, OR
  2. **Sprint Budget Cap** reached (`4` full-dev evals or `6–8h` wall-clock), OR
  3. **Target Reached** (`>= 0.8745` with PASS Gate 2 & `Coverage == 1.0`), OR
  4. **Calendar Freeze**: freeze new experiments at least 2 days before `2027-01-09` (`devtest` deadline); strict algorithm freeze during `2027-01-10..2027-01-31` (`test` window).
- **Mandatory Artifact Sync & Security**: Immediately sync every completed run to HF (`ndkhanhus27/mmcqa-2027-runs`) / Google Drive. Never commit tokens, credentials, or heavy files (`.zip`, `.parquet`, `.safetensors`, images).

## 4. Five Mandatory Evidence Gates

1. **Gate 1 — Full Traceability**: Every reported score maps 1-to-1 to `runs/<run_id>` (`run_manifest.json`, `scores.json`, `per_sample_scores.csv`, official scorer output).
2. **Gate 2 — Paired Bootstrap 95% CI**: Promote to `current_best_anchor` ONLY when `python tools/compare.py <anchor_run> <candidate_run>` yields **`ci_low > 0`** on exact matched `1,000` dev IDs, `Coverage == 1.0`, and controlled `Harm rate <= 18%`.
3. **Gate 3 — Zero Leakage**: Zero training on `dev`; zero use of `devtest` / `test` for training, tuning, or retrieval.
4. **Gate 4 — Smoke Gate Before Full Run**: Every full job in `molab/queue.json` depends via `"after": ["<smoke_id>"]` on a smoke job (enforced by `pytest`).
5. **Gate 5 — Always-Shippable Checkpoint**: Whenever a new anchor passes Gate 2, package and validate `submissions/best_checkpoint/prediction.zip` via `tools/package_submission.py` (`format OK`, `1000/1000`).

## 5. Skill Routing Map (`.agents/skills/` — 17 Curated Skills)

| Research Phase | Skill(s) to Load | Purpose |
|---|---|---|
| **Orchestration** | `autoresearch`, `mmcqa-molab-sprint` | Two-loop autonomous research + Molab `queue.json` / Gate 1–5 execution |
| **Ideation & Pivots** | `brainstorming-research-ideas` | Structured hypothesis generation when hitting a plateau or after Per-Axis Kill |
| **SFT & Recipes** | `peft`, `ml-training-recipes` | rsLoRA/DoRA setup, LR/regularization stability on 96GB Blackwell |
| **Distillation & RL** | `knowledge-distillation`, `grpo-rl-training`, `trl-fine-tuning`, `simpo` | Distilling offline multi-VLM teacher on `train`; online `mmBERT`-reward GRPO |
| **Merging & Serving** | `model-merging`, `vllm` | Same-architecture adapter merging (TIES/DARE/Linear); fast batched VLM serving/MBR |
| **Selective RAG** | `faiss`, `clip` | Optional high-precision (`<= 15%` gated) visual/cultural retrieval |
| **Provenance & Audit** | `ara-research-manager`, `rigor-reviewer` | Post-session `ara/` provenance recording; 6-dimension epistemic + 4-gate red-team audit |
| **ACL Paper** | `ml-paper-writing`, `academic-plotting` | 4-page ACL system paper drafting, verified citations, publication figures |

## 6. Standard Workspace Commands

```powershell
# 1. Local CPU unit tests (required before every git push)
python -m pytest tests -v

# 2. Queue status & dry-run
python tools/queue_worker.py --status
python tools/queue_worker.py --dry-run

# 3. Pull HF results & inspect leaderboard / Worst-30 report
python tools/pull_results.py
python tools/report.py --leaderboard
python tools/report.py --run runs/<run_id>

# 4. Gate 2 Paired Bootstrap 95% CI comparison
python tools/compare.py runs/<anchor_run> runs/<candidate_run>

# 5. Offline mmBERT-MBR over candidates.jsonl
python tools/eval_offline_mbr.py --candidates runs/<run>/candidates.jsonl --gold <dev.parquet> --out runs/<mbr_out>

# 6. Package submission, Red-Team Audit & ACL LaTeX tables
python tools/package_submission.py --pred runs/<run_id>/predictions.jsonl --ids <devtest_en.parquet> --out submissions/best_checkpoint
python tools/red_team_audit.py
python tools/paper_tables.py
```
