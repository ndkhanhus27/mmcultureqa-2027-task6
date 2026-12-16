# MMCultureQA 2027 — Automated Research Pipeline (Task 2 Textual · `qa_mena_en`)

Clean, reproducible research pipeline for **SemEval-2027 Task 6: MMCultureQA** (**Task 2: Textual Visual QA**, English MENA track `qa_mena_en`), engineered for **`molab.marimo.io` (NVIDIA RTX Pro 6000 96GB)** with Google Drive / Hugging Face sync, pinned official `mmBERT-base` Layer-17 scoring, Paired Bootstrap 95% CI gates, and offline `mmBERT-MBR`.

---

## Verified Starting Point

- **Current Anchor (`E1`)**: `Qwen/Qwen2.5-VL-3B-Instruct` + LoRA `e1-epoch1-v1` (`cfe955d5...`)
  - Full `dev` (`1,000` items): **`0.843533` BERTScore-F1**, `BLEU = 27.6193`, `ROUGE-L = 0.465898`, `Coverage = 1.0`.
- **Pending Full-Dev Candidate (`E3`)**: `e3-reasoning-sft-v3-best400-v1` (`d475ce09...`, selective reasoning `e3-selective-v2`, dev answer loss `0.9194`).
- **Official Scorer**: Pinned `mmcultureqa-semeval27/mmcultureqa` commit `a0a45bf4f1f007b918e8238aeb41a7aac25c3d2b` (`jhu-clsp/mmBERT-base` revision `c5955035435e2bf121cde7f3c8863ef52ff35d82`, Layer 17).

---

## Repository Layout

```text
.
├── AGENTS.md                        # Competition rules, Molab conventions & 5 Evidence Gates
├── KICKOFF.md                       # Sprint kickoff prompt for autonomous two-loop workflow
├── research-state.yaml              # Central anchor, hypotheses, and kill criteria
├── findings.md & research-log.md    # Empirical synthesis & chronological decision log
├── .agents/skills/mmcqa-molab-sprint/
├── configs/
│   ├── hf_assets.json               # Exact pinned HF revisions & adapter SHA-256 hashes
│   └── prompts.json                 # Exact E1, E3 (e3-selective-v2), and VLM prompts
├── docs/PROTOCOL.md                 # Zero-leakage contract & 5 orthogonal optimization axes
├── external/official_scorer/        # Verbatim pinned EvalAI scorer & format checker
├── molab/
│   ├── queue.json                   # Hot-reloaded experiment queue (Wave 0 -> Wave 9)
│   └── molab_worker.py              # Marimo notebook for molab.marimo.io (RTX Pro 6000 96GB)
├── src/                             # Core VLM runner, E3 parser, official scorer, MBR, review HTML, Drive/HF sync
├── tools/                           # run_job, queue_worker, report, compare (Bootstrap CI), eval_offline_mbr, package_submission
└── tests/                           # Local CPU unit test suite
```

---

## Quick Start

### 1. Local Verification (CPU)

```powershell
python -m pytest tests -v
python tools/queue_worker.py --status
python tools/queue_worker.py --dry-run
```

### 2. Run on `molab.marimo.io` (RTX Pro 6000 96GB)

1. Push this repository to GitHub (keep `.env` and heavy outputs untracked).
2. Open `molab/molab_worker.py` in **`molab.marimo.io`**, attach **NVIDIA RTX Pro 6000 (96GB)**, and configure optional Secrets (`GDRIVE_SYNC_DIR` or `RCLONE_REMOTE`, `HF_TOKEN`, `HF_RESULTS_REPO`).
3. Install `requirements-cloud.txt` once in the session, run `probe_only` first to confirm GPU/disk/Drive sync, then switch to `run_queue` to execute Wave 0 (Smoke Gates) -> Wave 1 (Full Dev E3 & E1).

### 3. Pull Results, Error Forensics, Gate 2 Comparison, MBR, Audit & Paper Tables

```powershell
python tools/pull_results.py
python tools/report.py --leaderboard
python tools/report.py --run runs/<run_id>
python tools/compare.py runs/<anchor_run> runs/<candidate_run>
python tools/eval_offline_mbr.py --candidates runs/runA/candidates.jsonl runs/runB/candidates.jsonl --gold <dev_en.parquet> --out runs/mbr_exp
python tools/package_submission.py --pred runs/<run_id>/predictions.jsonl --ids <devtest_en.parquet> --out submissions/best_checkpoint
python tools/red_team_audit.py
python tools/paper_tables.py
```
