# Experiment Plan — Sprint 3+ (`qa_mena_en` · Tier 2 `single_model_smart_compute`)

All runs enforce **5 Evidence Gates** (`AGENTS.md`), **Sprint Budget Caps** (`<= 3.5–4h`/job, `<= 4` full-dev evals, `<= 6–8h` wall-clock/sprint), **Per-Axis Kill** (`2` consecutive Gate-2 fails or `Delta P < -0.004` or `Harm > 18%`), and **Global Stop** (`3` consecutive fails or `< +0.0010` after `4h` GPU or Target `>= 0.8745`).

- **Active Tier-2 Anchor**: `W5-mbr-qwen3vl32b-only` (**`0.870343`** BERTScore-F1 on `N=1,000` dev)
- **1-Pass Greedy Reference**: `W8a-eval-qwen3vl32b-hires784k` (**`0.868156`**; current `submissions/best_checkpoint/prediction.zip`)
- **Offline Multi-VLM Teacher Ceiling**: `W11b-mbr-orchestrated-specialists` (**`0.876238`**)

---

## Completed Historical Summary (Sprints 1–2)

| Milestone | Best Run (`N=1,000` Dev) | BERTScore-F1 | Key Takeaway |
|---|---|---:|---|
| Legacy Baseline | `W1-full-e1-anchor` (`Qwen2.5-VL-3B` E1) | `0.843011` | Starting anchor (`BLEU=23.54`, `ROUGE-L=0.4651`). |
| Backbone Scaling + rsLoRA | `W5b-eval-qwen3vl32b-hires401k` (`Qwen3-VL-32B`) | `0.866839` | `Qwen3-VL` + 1-epoch BF16 rsLoRA+NEFTune dominates `Qwen2.5-VL`. |
| Hi-Res 1-Pass Greedy | `W8a-eval-qwen3vl32b-hires784k` (`786k px`) | `0.868156` | Zero-retrain `786k px` improves OCR & detail (`+0.0013` over `401k`). |
| 1-Model `mmBERT-MBR` (**Anchor**) | `W5-mbr-qwen3vl32b-only` (`401k px`) | **`0.870343`** | **PASS Gate 2** vs greedy (`+0.0035`, `p=0.0000`, `Harm 7.5%`). |
| Offline Preference Tuning (Killed) | `W9a-v3` SimPO (`0.865473`) / `W10-v3` mDPO (`0.866078`) | `0.866078` | Both failed Gate 2 vs `W8a` (`Harm 19–21%`); mDPO beat SimPO on Precision (`+0.0045` P). |
| Offline Multi-VLM Teacher Ref | `W11b-mbr-orchestrated-specialists` (5 VLMs) | `0.876238` | Proves `+0.0059` headroom above 1-model MBR; serves as `train`-only teacher. |

---

## Next Planned Sprint 3 Waves (Tier 2 — Max 4 Full-Dev Evals / Sprint)

| Wave | Axis & Domain Skills | Core Experiment | Kill / Promote Criterion |
|---|---|---|---|
| **S3-W1** | **Hi-Res `786k` 1-Model `mmBERT-MBR` via `vLLM`** (`vllm`, `mmcqa-molab-sprint`) | Generate 8 diverse candidates @ `786k px` (greedy + crop92 TTA + 6 calibrated samples) from 1 checkpoint (`W5` rsLoRA) via `vLLM`, then run GPU `mmBERT-MBR`. | Smoke `< 3 min`, VRAM `< 88GB`. Promote on PASS Gate 2 vs `0.870343` (`ci_low > 0`, `Harm <= 18%`). |
| **S3-W2** | **Offline Teacher Distillation on `train`** (`knowledge-distillation`, `peft`, `ml-training-recipes`) | Distill consensus answers from offline multi-VLM teacher on `train` (zero dev leakage) into 1 `Qwen3-VL-32B` student checkpoint (`0%` test-time overhead), evaluate both 1-pass greedy and 1-model `mmBERT-MBR`. | Kill if greedy `< 0.8682` or MBR fails Gate 2 vs active anchor (`Delta P < -0.004` or `Harm > 18%`). |
| **S3-W3** | **Online `GRPO` with Exact `mmBERT` F1 Reward** (`grpo-rl-training`, `trl-fine-tuning`) | Run KL-regularized online `GRPO` on hard `train` slices with exact `mmBERT-base` Layer-17 F1 reward (avoiding offline SimPO Precision collapse). | Kill after 2 fails or if `Delta P < -0.004` / `Harm > 18%`. |
| **S3-W4** | **Selective `<= 15%` Gated OCR / Visual Entity Specialist OR Adapter Merge** (`faiss`, `clip`, `model-merging`) | Only if `S3-W1..W3` leave residual OCR/landmark gaps in Worst-30: test high-precision `<= 15%` gated pass or TIES/Linear merge of winning 32B adapters. | Promote only on PASS Gate 2 vs active anchor. |
| **Finalize** | **Audit, Submission & ACL 4-Page Paper** (`ara-research-manager`, `rigor-reviewer`, `ml-paper-writing`, `academic-plotting`) | Run `submit_devtest` for Tier-2 champion, package `submissions/best_checkpoint/prediction.zip` (`format OK`), pass `red_team_audit.py` (`4/4`) + 6-dimension ARA review, generate figures & draft `paper/main.tex`. | Freeze new experiments by `2027-01-07` (`devtest` deadline `2027-01-09`); lock Finalist for `test` (`2027-01-10..31`). |
