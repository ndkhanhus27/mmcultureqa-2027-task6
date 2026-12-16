# Research Findings — MMCultureQA SemEval-2027 (Task 2 · `qa_mena_en`)

Verified empirical findings tracked for direct inclusion in the mandatory **4-page ACL System Description Paper**.

---

## 1. Verified Baseline Anchor (Carried Over from Kaggle T4x2)

| Model / Run | Configuration | Split (`N`) | BERTScore-F1 | BLEU | ROUGE-L | Coverage | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **E1** (`Qwen2.5-VL-3B-Instruct` + LoRA `e1-epoch1-v1`) | `max_pixels=401408`, `max_new=128`, FP16 dec + FP32 vis | `dev` (`1000`) | **0.843533** | 27.6193 | 0.465898 | 1.0000 | **Current Anchor** |
| **E3** (`e3-reasoning-sft-v3-best400-v1`) | `e3-selective-v2`, `max_pixels=262144`, `max_new=512` | `dev` (`1000`) | *Pending* | *Pending* | *Pending* | *Pending* | Queued in Wave 0/1 |

### Key Verified Lessons from Prior Experiments
1. **FP16 VLM Numerical Stability**: Keeping the `Qwen2.5-VL-3B` vision encoder and patch merger in **FP32 outside autocast** while running the decoder in FP16 eliminates nonfinite `!!!!` generation collapse.
2. **Ungated RAG Degraded Performance on Subsets**: Prior retrieval attempts (PreFLMR over ~98k InfoSeek M2KR passages; ground-then-rank with parse failures / missing evidence) underperformed LoRA E1. Any future retrieval axis must use strict relevance gating and full 1,000-item dev verification.
3. **Observed E1 Error Categories**: Incomplete answers to multi-part questions, object/activity misidentification, wrong item utility/function, wrong MENA landmark/entity names, and weak visual grounding.

---

## 2. Molab RTX Pro 6000 (96GB) Campaign Results

*(Populated automatically after each verified run via `tools/report.py` and `tools/compare.py`.)*
