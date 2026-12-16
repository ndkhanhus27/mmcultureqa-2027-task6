Activate the `mmcqa-molab-sprint` skill to run a disciplined two-loop research sprint for **SemEval-2027 Task 6: MMCultureQA — Task 2 (Textual Visual QA, `qa_mena_en`)** on **`molab.marimo.io` (NVIDIA RTX Pro 6000 96GB)**.

### 1. Starting Anchor & Campaign Goals
- **Verified Anchor (`dev`, 1,000 items)**: **E1** (`Qwen2.5-VL-3B-Instruct` + LoRA `e1-epoch1-v1`) = **`0.843533` BERTScore-F1** (`jhu-clsp/mmBERT-base` Layer 17), `BLEU = 27.6193`, `ROUGE-L = 0.465898`, `Coverage = 1.0`.
- **Published HF Adapter Pending Full-Dev Eval**: **E3** (`e3-reasoning-sft-v3-best400-v1`, selective reasoning `e3-selective-v2`, dev answer loss `0.9194`).
- **Primary Goals**:
  1. Complete matched full-dev evaluation of **E3 vs E1** on all 1,000 `dev` IDs (Paired Bootstrap 95% CI + parse/cutoff/harm-rate forensics).
  2. Leverage **96GB BF16 VRAM on Molab** and MMCultureQA's **open-weight multi-model + MBR + TTA** rules to push `BERTScore-F1` past **`0.860+`** and toward **`0.880+`** with `PASS Gate 2`.
  3. Maintain an always-shippable, format-checked submission for **Dev-test** (deadline `2027-01-09`) and **Test** (`2027-01-10..2027-01-31`), while keeping all tables reproducible for the mandatory **4-page ACL system paper**.

### 2. Operating Protocol (Pull-Based Molab Worker)
- Read `AGENTS.md`, `docs/PROTOCOL.md`, `research-state.yaml`, `molab/queue.json`, and run `python tools/report.py --leaderboard`.
- For every code change or new experiment:
  1. Record a mechanistic hypothesis (`why`) and explicit `kill_criterion` in `molab/queue.json` and `research-state.yaml`.
  2. Ensure `python -m pytest tests -v` passes 100% before pushing.
  3. Require a **Smoke Gate** (`RUN_MODE=smoke`, 5–20 items) via `"after"` before enabling any **Full** run.
  4. Once `molab_worker.py` syncs results to Drive/HF/Git, run `tools/report.py` and `tools/compare.py`, inspect **Worst-30 errors** (Precision vs Recall, cultural knowledge, OCR, multi-part omissions, parse failures), and either Promote or Kill (apply **Fork-and-Flush** after 4 consecutive Gate-2 failures on the same axis).
