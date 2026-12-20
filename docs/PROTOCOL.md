# Research & Experimentation Protocol — MMCultureQA Task 2 (`qa_mena_en`)

Closed-loop experimentation protocol built on **`Orchestra-Research/AI-Research-SKILLs`** + **`mmcqa-molab-sprint`** for **SemEval-2027 Task 6 (MMCultureQA · Task 2 Textual Visual QA · English MENA)** on dual **`molab.marimo.io` NVIDIA RTX Pro 6000 (96GB)** workers (`w1`, `w2`).

---

## 1. Dataset Split & Zero-Leakage Contract

| Split | Size | Labeled | Allowed Usage |
|---|---:|:---:|---|
| **`train`** | `10,000` | Yes | SFT/PEFT, Knowledge Distillation targets from offline teachers, online RL (`GRPO`), and internal exemplar banks (exclude self-ID during retrieval). |
| **`dev`** | `1,000` | Yes | **Sole split for model, resolution, hyperparameter, MBR/gating selection, Paired Bootstrap Gate 2, and Worst-30 forensics.** |
| **`devtest`** | `1,000` | No | EvalAI Dev-test leaderboard (open until **2027-01-09**). Strictly excluded from training and tuning. |
| **`test`** | Blind | No | Official evaluation (**2027-01-10 to 2027-01-31**). Strict algorithm freeze — run locked Finalist only. |

---

## 2. Architecture Lock — Tier 2 (`single_model_smart_compute`)

- **Inference Cap**: Strictly **1 single open-weight VLM checkpoint** loaded at inference (`Qwen/Qwen3-VL-32B-Instruct` BF16 + 1 adapter).
- **Permitted Test-Time Compute**:
  - Single-model **`mmBERT-MBR`** (5–8 candidates from the same checkpoint via `vLLM` or batched sampling/TTA).
  - **Selective 2-pass OCR / Cultural RAG** gated to **`<= 15%`** hardest/text-heavy items, only if Precision is preserved.
- **Active Anchor to Beat**: **`W5-mbr-qwen3vl32b-only` = `0.870343` BERTScore-F1** (`1-pass greedy ref: W8a = 0.868156`; `offline multi-VLM teacher ref: W11b = 0.876238`).
- **Target**: **`>= 0.8745`** BERTScore-F1 on full 1,000 `dev` with **PASS Gate 2**.

---

## 3. Five-Step Experiment Loop & Guardrails

1. **Hypothesis & Kill Criterion (`why`)**:
   - Declare in `molab/queue.json` and `research-state.yaml`: *"Change X because mechanism Y, expecting Z; kill if Gate 2 fails or Harm > 18%."*
   - When opening a new axis or pivoting, invoke `brainstorming-research-ideas`.
2. **Local CPU Tests & Smoke Gate (`Gate 4`)**:
   - Pass `python -m pytest tests -v` and `python tools/queue_worker.py --dry-run` before pushing.
   - Gate every full job via `"after": ["<smoke_id>"]` (`5–20` items, `< 3 min`, VRAM `< 88GB/96GB`, `0 OOM`, `0 nonfinite`, `Coverage == 1.0`).
3. **Molab GPU Execution (`<= 3.5–4.0h` / job) & Immediate Sync**:
   - Workers `w1` & `w2` (`max_session_hours: 11.2`) execute jobs, checkpoint incrementally, score with pinned `jhu-clsp/mmBERT-base` Layer 17, and immediately sync to HF (`ndkhanhus27/mmcqa-2027-runs`).
4. **Forensics & Statistical Gate (`Gate 2`)**:
   - Run `python tools/report.py --run runs/<run_id>` (Worst-30, P/R, length ratio, `review.html`) and `python tools/compare.py runs/<anchor_run> runs/<candidate_run>` (**Paired Bootstrap 95% CI** on exact 1,000 dev IDs).
   - **Promote ONLY on PASS Gate 2**: `ci_low > 0`, `Coverage == 1.0`, `Harm rate <= 18%`.
5. **Kill, Stop & Epilogue**:
   - **Per-Axis Kill**: **2 consecutive Gate-2 fails** on one axis, OR `Delta BERTScore-P < -0.004`, OR `Harm rate > 18%`, OR 2 repeated Smoke Gate OOM/infra failures.
   - **Global Stop & Auto-Finalize**: **3 consecutive Full-Dev Gate-2 fails**, OR marginal gain `< +0.0010` after `> 4h` GPU, OR Sprint Budget Cap (**`4` Full-Dev Evals** / **`6–8h` wall-clock**), OR Target (`>= 0.8745`), OR Calendar Freeze (`2027-01-07` / `2027-01-10`).
   - **Post-Session Epilogue**: Run `ara-research-manager` to log decisions/dead ends/claims into `ara/`, update `findings.md`, refresh `submissions/best_checkpoint/prediction.zip`, and run `rigor-reviewer` (`tools/red_team_audit.py` + 6-dimension ARA review).

---

## 4. Active Tier-2 Optimization Axes (Sprint 3+)

1. **Axis A — Fast Serving (`vLLM`) + High-Res 1-Model `mmBERT-MBR`**:
   - Serve `Qwen3-VL-32B` (`W5` rsLoRA) @ `786k px` via `vLLM` to generate diverse high-res candidates (greedy + crop TTA + calibrated temperature samples) in minutes, then run exact `mmBERT-base` Layer-17 MBR (`vllm`, `mmcqa-molab-sprint`).
2. **Axis B — Offline Multi-VLM Teacher Distillation on `train` (0% Inference Overhead)**:
   - Generate consensus answers on `train` (`10,000` items, zero dev/devtest leakage) using offline multi-VLM teacher (`W11b` / `Qwen3-VL-32B + Qwen3-VL-8B` MBR), filter high-F1 consensus targets, and distill into 1 single `Qwen3-VL-32B` student (`knowledge-distillation`, `peft`, `ml-training-recipes`).
3. **Axis C — Online Metric-Aligned RL (`GRPO`) with Exact `mmBERT` Layer-17 F1 Reward**:
   - Unlike offline SimPO/mDPO (which degraded Precision in Sprint 2), optimize group-relative online rollouts on `train` directly with exact `mmBERT-base` Layer-17 F1 + KL regularization to protect Precision (`grpo-rl-training`, `trl-fine-tuning`).
4. **Axis D — High-Precision Selective 2-Pass OCR / Cultural Retrieval (`<= 15%` Gated)**:
   - Trigger targeted Arabic/French OCR or zero-leakage MENA visual-entity retrieval strictly on `<= 15%` high-uncertainty/text-heavy dev slices (`faiss`, `clip`), killing immediately if `Delta P < -0.004`.
5. **Axis E — Same-Architecture Merging & ACL Paper Finalization**:
   - Consolidate winning `Qwen3-VL-32B` adapters via `model-merging` (TIES/DARE/Linear), run `rigor-reviewer`, and draft the mandatory 4-page ACL paper (`ml-paper-writing`, `academic-plotting`).
