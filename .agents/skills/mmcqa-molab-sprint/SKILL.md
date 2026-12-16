---
name: mmcqa-molab-sprint
description: Orchestrates a structured two-loop research workflow for SemEval-2027 Task 6 (MMCultureQA, Task 2 Textual VQA, qa_mena_en) using a pull-based Molab RTX Pro 6000 (96GB) worker, official mmBERT Layer-17 scorer, Paired Bootstrap CI gates, and offline mmBERT-MBR.
---

# MMCultureQA Molab Research Orchestrator

Enforce `AGENTS.md` and `docs/PROTOCOL.md` strictly throughout every iteration.

## 1. Two-Loop Architecture

### Bootstrap (First Turn)
1. Read `research-state.yaml`, `molab/queue.json`, and run `python tools/report.py --leaderboard`.
2. Verify local tests pass (`python -m pytest tests -v`).
3. Confirm the hardware probe (`W0-probe-env`) has verified GPU model, VRAM, BF16 support, `/tmp` disk space, and Drive/HF sync target on `molab.marimo.io`.

### Inner Loop (Matched-Control Atomic Experiments)
1. Select one high-leverage hypothesis with an explicit **Kill Criterion** (`why`).
2. Change **one orthogonal factor** relative to `current_best_anchor` whenever possible.
3. Add a `smoke` job (`5`–`20` dev items) and a dependent `full` job (`"after": ["<smoke_id>"]`) in `molab/queue.json`.
4. Run `python -m pytest tests -v` and `python tools/queue_worker.py --dry-run` before pushing to Git for `molab_worker.py`.
5. Never skip Smoke Gate before launching multi-hour training or full 1,000-item generation.

### Outer Loop (Error Forensics & Fork-and-Flush)
1. After each completed full dev run, execute:
   - `python tools/report.py --run runs/<run_id>`
   - `python tools/compare.py runs/<anchor_run> runs/<candidate_run>`
2. Inspect **BERTScore-P vs BERTScore-R**, **length ratio**, **parse status**, **per-country F1**, and **Worst-30 / Top-20 regressions** in `review.html`.
3. Categorize root failure modes:
   - *Missing detail / low Recall* (answer too short or omits second part of multi-part question)
   - *Verbosity / hallucination / low Precision* (extra unsupported cultural trivia)
   - *Visual grounding / OCR error* (misread sign, wrong object/material/activity)
   - *MENA cultural entity gap* (wrong landmark, dish, garment, or tradition name)
   - *Formatting / parser cutoff* (E3 unclosed `<reasoning>` or `<answer>`)
4. **Promote Rule**: Promote to `current_best_anchor` ONLY on `PASS Gate 2` (`ci_low > 0` on Paired Bootstrap 95% CI over 1,000 dev IDs, `Coverage == 1.0`). Immediately update `research-state.yaml`, `findings.md`, and `research-log.md`.
5. **Fork-and-Flush Rule**: If 4 consecutive experiments on the same axis fail Gate 2, stop tweaking that axis and pivot to an orthogonal axis in `docs/PROTOCOL.md` (Section 3).

## 2. Finalization & Paper Readiness
- Before `2027-01-09` (Dev-test deadline) and `2027-01-31` (Test deadline), package the verified finalist via `tools/package_submission.py` so `external/official_scorer/check_format.py` passes with exact split IDs and `0` empty answers.
- Keep `findings.md` and `research-state.yaml` synced with exact run IDs and CI intervals so all tables for the mandatory 4-page ACL system paper are directly traceable.
