---
name: mmcqa-molab-sprint
description: Project-specific execution orchestrator for SemEval-2027 Task 6 (MMCultureQA, Task 2 Textual VQA, qa_mena_en) on dual Molab RTX Pro 6000 (96GB) workers under Tier 2 (single_model_smart_compute), enforcing 5 Evidence Gates, Budget/Stopping caps, and EvalAI submission packaging.
---

# MMCultureQA Molab Sprint Executor (Tier 2: `single_model_smart_compute`)

Enforce `AGENTS.md` and `docs/PROTOCOL.md` strictly throughout every sprint. Pair with `autoresearch` for two-loop orchestration and route implementation details to domain skills (`peft`, `knowledge-distillation`, `grpo-rl-training`, `vllm`, `model-merging`, `ml-training-recipes`, `faiss`, `clip`).

## 1. Locked Tier-2 Constraints & Anchors
- **Inference Cap**: Strictly **1 open-weight VLM checkpoint** loaded at inference (`Qwen3-VL-32B-Instruct` BF16 + 1 adapter).
- **Allowed Smart Test-Time Compute**: 1-model `mmBERT-MBR` (5–8 candidates, ideally via `vLLM`) or selective 2-pass OCR/RAG gated to `<= 15%` items.
- **Active Anchor**: `W5-mbr-qwen3vl32b-only` (**`0.870343`** BERTScore-F1 on `N=1,000` dev; 1-pass greedy ref `W8a` = `0.868156`; offline teacher ref `W11b` = `0.876238`).
- **Target**: **`>= 0.8745`** BERTScore-F1 with **PASS Gate 2**.

## 2. Sprint Execution Loop

### Bootstrap
1. Read `AGENTS.md`, `research-state.yaml`, `molab/queue.json`, and run `python tools/report.py --leaderboard`.
2. Run `python -m pytest tests -v` before touching `molab/queue.json`.

### Inner Loop (Matched-Control Jobs on `w1` & `w2`)
1. Formulate 1 hypothesis + Kill Criterion (`why`), consulting `brainstorming-research-ideas` if starting a new axis.
2. Add a `smoke` job (`5–20` items, `< 3 min`, VRAM `< 88GB`) and a dependent `full` job (`"after": ["<smoke_id>"]`, runtime `<= 3.5–4.0h`) in `molab/queue.json`.
3. Verify `python -m pytest tests -v` and `python tools/queue_worker.py --dry-run`, commit, and `git push origin main`.
4. Pull completed runs via `python tools/pull_results.py` and run:
   - `python tools/report.py --run runs/<run_id>`
   - `python tools/compare.py runs/<anchor_run> runs/<candidate_run>`

### Outer Loop (Per-Axis Kill & Global Stop)
- **Promote ONLY on PASS Gate 2**: `ci_low > 0`, `Coverage == 1.0`, `Harm rate <= 18%`. Immediately update `research-state.yaml`, `findings.md`, and refresh `submissions/best_checkpoint/prediction.zip`.
- **Per-Axis Kill**: Kill axis immediately after **2 consecutive Gate-2 fails**, OR `Delta BERTScore-P < -0.004`, OR `Harm rate > 18%`, OR 2 repeated Smoke Gate OOM/infra failures.
- **Global Stop & Auto-Finalize**: Stop sprint on **3 consecutive Full-Dev Gate-2 fails**, OR marginal gain `< +0.0010` after `> 4h` GPU, OR Sprint Budget Cap (**`4` Full-Dev Evals** / **`6–8h` wall-clock**), OR Target (`>= 0.8745`), OR Calendar Freeze (`2027-01-07` for devtest / `2027-01-10` for test).

## 3. Mandatory Sprint Epilogue & Finalization
1. Set `"halt": true` in `molab/queue.json` and `git push origin main` to halt `w1` & `w2` cleanly.
2. Run `tools/package_submission.py` (`format OK`, `1000/1000`), `tools/red_team_audit.py` (`4/4 PASS`), and `tools/paper_tables.py`.
3. Invoke `ara-research-manager` as a post-session epilogue to record decisions, experiments, dead ends, claims, and pivots in `ara/`.
4. Before EvalAI submission or paper submission, run `rigor-reviewer` (both 4-gate technical audit and 6-dimension ARA epistemic review) and draft/plot via `ml-paper-writing` + `academic-plotting`.
