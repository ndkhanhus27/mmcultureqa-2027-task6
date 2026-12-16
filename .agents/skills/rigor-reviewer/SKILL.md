---
name: rigor-reviewer
description: Independent Red-Team Audit checklist and verification skill before EvalAI submissions and ACL system paper drafting for MMCultureQA SemEval-2027 Task 6.
---

# Rigor Reviewer & Red-Team Audit Skill

Before finalizing any EvalAI Dev-test / Test submission or publishing numbers in `paper/main.tex`, execute `python tools/red_team_audit.py` and manually verify all 4 Gates:

1. **Gate A — Open-Weight & Provenance Compliance**:
   - Every inference model has publicly released weights (no GPT/Gemini/Claude on `devtest`/`test`, including precomputed features).
   - No adapter loaded from floating `main`; E1 and E3 are never stacked.
   - `precision_mode` matches numerical safety rules (`fp16_fp32_vision` for E1/E3; `bf16` for new Blackwell models; `0` nonfinite outputs).
2. **Gate B — Zero Evaluation Leakage**:
   - `dev` never used for training weights; `devtest` and `test` never used for training, prompt selection, threshold tuning, or retrieval corpus indexing.
3. **Gate C — Format & Coverage Integrity**:
   - `submissions/best_checkpoint/prediction.zip` passes `external/official_scorer/check_format.py` against exact split IDs with `0` empty answers (`Coverage == 1.0`), `0` duplicate IDs, and recorded SHA-256.
4. **Gate D — Statistical & Paper Traceability**:
   - Every number in `findings.md` and `paper/main.tex` maps 1-to-1 to a verified `runs/<run_id>/scores.json` and Paired Bootstrap 95% CI output from `tools/compare.py`.
   - Mandatory OASIS citation (`alam2025everydaymmqa`) is present in `paper/custom.bib` and cited in `paper/main.tex`.
