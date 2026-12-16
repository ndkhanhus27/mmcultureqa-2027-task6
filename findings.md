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

| Model / Run | Configuration | Split (`N`) | BERTScore-F1 | P / R | BLEU | ROUGE-L | Cov | Gate 2 vs E1 |
|---|---|---:|---:|---|---:|---:|---:|---|
| `20261216T163525Z_W1-full-e1-anchor` | E1 (`Qwen2.5-VL-3B` LoRA, `bs=32`, `max_px=401408`) | `dev` (`1000`) | **0.843011** | `0.8498 / 0.8380` | 23.5424 | 0.465073 | 1.0000 | Matched Anchor |

### E1 Full-Dev Worst-30 Error Forensics (`20261216T163525Z_W1-full-e1-anchor`)
- **Precision > Recall gap (`+0.0118`)**: `P=0.8498` vs `R=0.8380`, mean length `23.61` vs gold `25.17` words (`0.94x`).
- **Dominant Failure Modes**:
  1. **MENA Cultural Entity & Knowledge Gaps**: Missed *robotic jockeys* in camel racing (`#03, #06`), *Zamzam water* (`#05`), *pigeon towers* (`#07`, hallucinated `al-jibn`), *Qatar pearl diving* (`#10`), *The Pointe Dubai* (`#23`), *Fanar Islamic Cultural Center* (`#25`), and *Fantasia* equestrian performance (`#30`).
  2. **Arabic/Protest Sign OCR**: Misread Libyan protest banners (`#02`) and Moroccan student repatriation signs (`#22`).
  3. **Fine-Grained Visual Grounding**: Confused pistachio ice cream roll with flatbread (`#20`) and horses with camels (`#29`).
- **Strategic Implication**: 3B backbone capacity is the primary bottleneck; scaling to `Qwen2.5-VL-7B/32B` + cross-family open-weight VLMs + `mmBERT-MBR` directly targets all three failure modes.
