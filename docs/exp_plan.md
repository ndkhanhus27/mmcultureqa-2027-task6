# Experiment Plan — Waves 0 to 6 (`qa_mena_en` · Molab RTX Pro 6000 96GB)

All waves enforce **5 Evidence Gates** (`AGENTS.md`): Full Traceability, Gate 2 Paired Bootstrap 95% CI (`ci_low > 0` on 1,000 dev IDs, `Coverage == 1.0`), Zero Leakage, Smoke Gate (`after`), and Always-Shippable Checkpoint.

| Wave | Axis | Key Jobs | Hypothesis & Kill Criterion |
|---|---|---|---|
| **W0** | Infra & Smoke Gates | `W0-probe-env`, `W0-smoke-e3`, `W0-smoke-e1` | Confirm RTX Pro 6000 (96GB), BF16, disk, Drive/HF sync, 0 nonfinite outputs, valid E3 parser, and exact official `mmBERT` Layer-17 scorer. |
| **W1** | E3 vs E1 Matched Dev | `W1-full-e3-native`, `W1-full-e1-anchor` | Determine if E3 (`e3-selective-v2`, best step 400) beats E1 (`0.843533`) on full 1,000 dev via `tools/compare.py`. Kill promotion if `ci_low <= 0` or parse failure drops Coverage. |
| **W2** | `mmBERT-MBR` + TTA | `W1-sample-e1-mbr`, `W2-sample-e3-mbr`, offline `eval_offline_mbr.py` | Optimize expected `mmBERT-base` Layer-17 BERTScore-F1 (and calibrated $F_\beta$) over E1 + E3 + TTA + stochastic candidates. Kill if Gate 2 fails vs best greedy single model. |
| **W3** | 96GB BF16 VLM Scaling | `W2-smoke-qwen7b-train` -> `W2-train-qwen7b-rslora`, `W3-train-qwen32b-rslora` (+ `Gemma-3-27B` / `Qwen3-VL`) | Scale from 3B to 7B–32B with rsLoRA + NEFTune (`NEFT_ALPHA=5.0`) + cosine LR + best-dev checkpointing to resolve MENA cultural entity and visual grounding errors. Kill any backbone failing Smoke Gate or Gate 2. |
| **W4** | Multi-VLM Ensemble MBR & `Iso-C` Merging | `merge_adapters` (Linear / TIES / `Iso-C`) + cross-family open-weight `mmBERT-MBR` | Consolidate same-architecture multi-seed adapters via `Iso-C` and combine diverse open-weight VLM families via `mmBERT-MBR`. Promote only on PASS Gate 2. |
| **W5** | Gated Cultural Retrieval & Preference Alignment | Gated Wiki/Wikidata BM25+RRF (`RAG_MIN_SCORE`), length/P-R alignment | Trigger retrieval strictly on knowledge-deficient slices identified in Worst-30 forensics; kill immediately if Precision drops or Gate 2 fails. |
| **W6** | Red-Team Audit, Submission & ACL Paper | `W9-submit-devtest-*`, `package_submission.py`, `red_team_audit.py`, `paper_tables.py` | Pass 4/4 Red-Team Audit gates, validate EvalAI Dev-test (`<= 2027-01-09`) and Test (`2027-01-10..31`), and compile 4-page ACL paper with mandatory OASIS citation. |
