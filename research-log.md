# Research Log — MMCultureQA Task 2 (`qa_mena_en`)

## 2026-12-16 — Clean Repository Initialization for Molab RTX Pro 6000 (96GB) Automation

- **Context**: Transitioned from quota-constrained Kaggle T4x2 (~20h/week) to **`molab.marimo.io` (NVIDIA RTX Pro 6000 Blackwell 96GB VRAM)** with Google Drive and Hugging Face Hub artifact sync.
- **Architectural Decisions**:
  1. Initialized a clean, self-contained repository preserving full provenance and pinned SHAs for all existing public HF assets (`Qwen2.5-VL-3B-Instruct`, `QCRI/MMCQA-SemEval27`, adapters `E1` and `E3`, dev probes, pinned official scorer commit `a0a45bf4...`, `mmBERT-base` revision `c5955035...` Layer 17).
  2. Implemented a **Pull-Based Molab Queue Worker** (`molab/molab_worker.py` + `tools/queue_worker.py` + `molab/queue.json`) with mandatory Smoke Gates (`after`), per-item checkpointing for 12h session resilience, and automatic Google Drive / HF sync after every job.
  3. Built local analysis and submission tooling: `tools/report.py` (leaderboard + Worst-30), `tools/compare.py` (Paired Bootstrap 95% CI — Gate 2), `tools/eval_offline_mbr.py` (`mmBERT-base` Layer-17 MBR), and `tools/package_submission.py` (official `check_format.py` validation).
- **Next Steps**: Run Wave 0 (`W0-probe-env`, `W0-smoke-e3`, `W0-smoke-e1`) on `molab.marimo.io`, followed by Wave 1 full-dev evaluation of E3 and E1 (producing matched `per_sample_scores.csv` and candidate pools for Gate 2 comparison and offline `mmBERT-MBR`).
