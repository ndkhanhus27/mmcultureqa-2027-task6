# Research & Experimentation Protocol — MMCultureQA Task 2 (`qa_mena_en`)

Closed-loop experimentation protocol adapted from autonomous two-loop research workflows for **SemEval-2027 Task 6 (MMCultureQA · Task 2 Textual Visual QA · English MENA)** on **`molab.marimo.io` (NVIDIA RTX Pro 6000 96GB)**.

---

## 1. Dataset Split & Zero-Leakage Contract

| Split | Size | Labeled | Allowed Usage |
|---|---:|:---:|---|
| **`train`** | `10,000` | Yes | SFT/LoRA/DoRA/RL training and internal exemplar banks (exclude self-ID during training retrieval). |
| **`dev`** | `1,000` | Yes | **Sole split for model, prompt, resolution, hyperparameter, TTA/MBR selection, and error forensics.** |
| **`devtest`** | `1,000` | No | EvalAI Dev-test leaderboard (open until **2027-01-09**). Strictly excluded from training and tuning. |
| **`test`** | Blind | No | Official evaluation (**2027-01-10 to 2027-01-31**). Run locked Finalist configs only. |

The two **dev probes** (`lora-e1-low80-rand20-v1` and `lora-e1-stratified100-v1`) are diagnostic subsets only; never report probe averages as full-dev metrics.

---

## 2. Five-Step Experiment Loop

1. **Hypothesis & Kill Criterion (`why`)**:
   - Declare in `molab/queue.json` and `research-state.yaml`: *"Change X because mechanism Y, expecting Z; kill if Gate 2 fails."*
   - **Matched Control**: Vary one orthogonal factor at a time whenever possible. When native configs differ across multiple dimensions (e.g., E1 `401408 px` vs E3 `262144 px`), label the comparison explicitly as system-level or run a resolution-matched control.
2. **Local CPU Tests & Smoke Gate (`RUN_MODE=smoke`)**:
   - Pass `python -m pytest tests -v` locally.
   - Gate every full job in `molab/queue.json` with `"after": ["<smoke_id>"]` (`5`–`20` dev items) verifying 0 OOM, 0 nonfinite outputs, `Coverage == 1.0`, valid parsing, and runtime within the 12h cap.
3. **Molab GPU Execution & Immediate Sync**:
   - `molab_worker.py` pulls pending jobs, checkpoints per item (resume-safe across 12h restarts), scores with the exact pinned official scorer (`jhu-clsp/mmBERT-base` Layer 17), and syncs artifacts to **Google Drive / Hugging Face** immediately after each job.
4. **Error Forensics & Statistical Testing (`report.py` & `compare.py`)**:
   - Inspect `BERTScore-F1/P/R`, `BLEU`, `ROUGE-L`, `Coverage`, word-length ratio (`pred/gold`), parse statuses, and per-country breakdown.
   - Run `python tools/compare.py <anchor_run> <candidate_run>` for **Paired Bootstrap 95% CI**, `p-value`, `n_gain / n_loss`, `harm_rate`, and inspect **Worst-30** and **Top-20 regressions** in `review.html`.
5. **Promote / Kill & Packaging**:
   - **PASS Gate 2** (`ci_low > 0`, `Coverage == 1.0`, clean format) -> update `current_best_anchor` in `research-state.yaml`, update `findings.md` & `research-log.md`, and refresh `submissions/best_checkpoint/`.
   - **FAIL Gate 2** -> record the negative result with root cause. After **4 consecutive Gate-2 failures** on one axis, invoke **Fork-and-Flush** and pivot to a new orthogonal axis.

---

## 3. Five Orthogonal Optimization Axes (RTX Pro 6000 96GB)

1. **Axis 1 — E1 vs E3 Verification & Error Forensics (Wave 0–1)**:
   - Finish full-dev E3 (`e3-selective-v2`), compare paired against E1 (`0.843533`), isolate resolution effects (`262144` vs `401408`) and parse/cutoff errors.
2. **Axis 2 — Open-Weight VLM Backbone Scaling in 96GB BF16 (Wave 2)**:
   - Scale beyond 3B to stronger open-weight VLMs in native BF16: `Qwen2.5-VL-7B-Instruct`, `Qwen2.5-VL-32B-Instruct`, `Qwen3-VL`, `Gemma-3-27B-IT`, `InternVL3` with LoRA/rsLoRA on `qa_mena_en` train (10k).
3. **Axis 3 — `mmBERT-MBR` & Multi-Model Open-Weight Ensembles (Wave 3)**:
   - Generate $K$ diverse candidates (multiple open-weight VLMs + sampling + meaning-preserving TTA) and select the answer maximizing expected **`jhu-clsp/mmBERT-base` Layer-17 BERTScore-F1** (or calibrated $F_\beta$).
4. **Axis 4 — Data Curation, Length Alignment & Metric-Aligned Preference/RL Tuning (Wave 4)**:
   - Align answer conciseness/completeness with reference length (`P` vs `R`), test DPO/SimPO/GRPO with direct `mmBERTScore-F1` rewards.
5. **Axis 5 — Strictly Gated Cultural Retrieval (Wave 5)**:
   - Trigger public MENA cultural knowledge retrieval (Wikipedia/Wikidata, zero leakage) only on entity-knowledge-deficient slices identified by Worst-30 forensics, guarded by strict relevance thresholds to protect Precision.
