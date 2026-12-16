---
name: autoresearch
description: Two-loop autonomous research orchestration for MMCultureQA (SemEval-2027 Task 6). Manages continuous inner-loop matched-control experiments, outer-loop error forensics and literature synthesis, Fork-and-Flush pivots, and publication-ready documentation.
---

# Autoresearch Two-Loop Protocol

Maintain structured research memory (`research-state.yaml`, `findings.md`, `research-log.md`) and run a disciplined two-loop research cycle.

## Loop Architecture

```text
BOOTSTRAP (once)
  Read AGENTS.md, research-state.yaml, molab/queue.json, leaderboard
  Verify local tests pass and Molab hardware probe succeeded

INNER LOOP (fast, matched-control iterations)
  Pick hypothesis + Kill Criterion -> implement/configure 1 orthogonal change ->
  run pytest + queue dry-run -> pass Smoke Gate -> run Full 1,000-item dev ->
  pull results -> run report.py + compare.py (Gate 2 Bootstrap 95% CI) ->
  record outcome in research-state.yaml

OUTER LOOP (periodic synthesis & pivoting)
  Inspect Worst-30 and Top-20 regressions across runs ->
  diagnose Precision vs Recall, cultural entity gaps, OCR, length mismatch, parse failures ->
  search arXiv / ACL Anthology / Hugging Face Papers when stuck ->
  apply Fork-and-Flush after 4 consecutive Gate-2 failures on the same axis ->
  update findings.md & research-log.md -> design next Wave

FINALIZE (before EvalAI deadlines)
  Run tools/red_team_audit.py (PASS 4/4 Gates) ->
  package submission via tools/package_submission.py ->
  generate LaTeX tables via tools/paper_tables.py ->
  finalize 4-page ACL paper in paper/main.tex
```

## Research Discipline
- **Lock before running**: Record hypothesis and Kill Criterion in `molab/queue.json` (`why`) before launching GPU execution.
- **Negative results are progress**: Log every refuted hypothesis in `research-state.yaml` and `findings.md` with root cause so failed paths are never repeated.
- **Evidence over intuition**: Never promote a candidate without `PASS Gate 2` (`ci_low > 0`, `Coverage == 1.0`) on exact matched 1,000 dev IDs.
- **No silent scorer or split drift**: Keep official scorer commit `a0a45bf4...` and `jhu-clsp/mmBERT-base` revision `c5955035...` Layer 17 unchanged across all comparisons.
