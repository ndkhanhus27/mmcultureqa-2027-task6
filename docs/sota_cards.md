# SOTA Literature Cards (2024–2026) — Single-Model Culturally Grounded VQA (`qa_mena_en`)

Verified 2024–2026 arXiv / ACL / EMNLP / CVPR literature synthesized for **SemEval-2027 Task 6 (MMCultureQA, Task 2 Textual VQA, `qa_mena_en`)** under a **Strict Single-Model Inference** constraint (1 single open-weight checkpoint at test time; multi-model ensembles restricted to offline reference/teacher roles).

---

## Card 1 — Culturally Grounded Multilingual VQA (OASIS & CVQA)

- **Key Papers**:
  - **OASIS / EverydayMMQA** (`arXiv:2510.06371`, 2025–2026; mandatory competition citation `alam2025everydaymmqa`): Large-scale MENA culturally grounded visual & spoken QA benchmark across 18 countries and Arabic/English varieties, emphasizing pragmatic, historical, and everyday cultural reasoning beyond generic object recognition.
  - **CVQA** (`arXiv:2406.05967`, 2024): Native-speaker curated culturally diverse VQA benchmark demonstrating that Western-centric pretraining creates systematic entity and cultural blind spots in MLLMs.
- **Observed Diagnosis on `qa_mena_en` (`W4-eval-qwen3vl8b-rslora` Worst-30)**:
  - Even our strongest 8B model (`0.864283` F1) still hallucinates specific MENA landmarks/entities (*Fanar Islamic Cultural Center* → "Al Firdous Tower", *Al Masmak Fortress* → "Bahrain Fort", *National Assembly of Kuwait* → "Al Fateh Mosque", *Pigeon Towers* → "Barjeel").
- **Single-Model Action**: Scale single-checkpoint capacity (`Qwen3-VL-32B-Instruct`, `dev_loss=0.6815`) and pair with **strictly gated Wikipedia/cultural retrieval** (`src/retrieval.py`) only when entity evidence passes a calibrated relevance gate.

---

## Card 2 — Arabic & Multilingual Scene Text / OCR in VLMs (`Qwen3-VL` & End-to-End Parsing)

- **Key Papers & Architecture**:
  - **Qwen3-VL** (2025–2026, Alibaba Qwen): Introduces **Interleaved-MRoPE** (improved spatial-temporal positional encoding) and **DeepStack** (multi-level ViT feature fusion into the LLM decoder), expanding native OCR to 30+ languages including cursive RTL Arabic, low-light/tilted scene text, and historical signage.
  - **Mechanistic OCR Routing & Visual Unit-Test RL (ACL / arXiv 2025–2026, e.g., OLMOCR)**: End-to-end native tokenization outperforms brittle OCR-pipeline cascades on multilingual signage, provided resolution (`max_pixels`) preserves legibility.
- **Empirical Confirmation in Our Sprint**:
  - Switching from `Qwen2.5-VL-7B` (`0.854514` F1, `27.22` BLEU) to **`Qwen3-VL-8B-Instruct`** (`0.864283` F1, `30.35` BLEU) at identical `401k px` yielded **`+0.0098` F1** and **`+3.12` BLEU** in a single checkpoint.
  - Residual Worst-30 errors (`#03` Libyan protest banners, `#20` Bahrain 2011 election booth) confirm that `Qwen3-VL-32B` + higher-resolution evaluation (`max_pixels=401408`) directly targets fine Arabic text.

---

## Card 3 — Reference-Free Preference Optimization & Metric-Aligned Distillation (`SimPO` / `V-DPO` / `GRPO`)

- **Key Papers**:
  - **SimPO: Simple Preference Optimization** (`arXiv:2405.14734`, NeurIPS 2024): Replaces DPO's reference model with the length-normalized average log-probability reward $r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|} \log \pi_\theta(y|x)$ and target reward margin $\gamma > 0$:
    $$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|x) - \gamma\right)\right]$$
    Eliminates reference-model VRAM overhead, prevents length exploitation, and aligns generation directly with sequence-level quality.
  - **V-DPO / RE-ALIGN / CW-DPO (ACL 2024–2025)**: Constructs multimodal preference pairs (`chosen` vs `rejected`) grounded in visual faithfulness to suppress entity hallucinations.
  - **GRPO (DeepSeek, 2025–2026) & Preference Distillation (2025–2026)**: Critic-free group-relative optimization and preference-based distillation transfer multi-model teacher quality into a **single student checkpoint** with **zero test-time latency overhead**.
- **Single-Model Action**:
  - Construct strictly `train`-only preference pairs `(y_w, y_l)` scored by exact **`jhu-clsp/mmBERT-base` Layer-17 BERTScore-F1** (comparing high-F1 gold/teacher answers against hard-negative on-policy student samples), then run **SimPO** fine-tuning on our best single VLM checkpoint (0 inference latency overhead, 0 dev/test leakage).

---

## Card 4 — Gated & Adaptive Multimodal RAG with Abstention (`MMA-RAG` / `CtrlA` / `Wiki-LLaVA`)

- **Key Papers**:
  - **Ask in Any Modality: A Comprehensive Survey on Multimodal RAG** (ACL Findings, 2025): Establishes that ungated retrieval degrades VQA accuracy via irrelevant context injection ("harmful retrieval" — already empirically observed in our prior PreFLMR experiments).
  - **Adaptive / Gated Multimodal RAG (`MMA-RAG`, `CtrlA`, Gated Multimodal Units, arXiv 2025–2026)**: Gates external Wikipedia entity retrieval using calibrated relevance/confidence thresholds, falling back to pure parametric VLM memory whenever retrieval confidence is below threshold.
- **Single-Model Action**:
  - Use `GatedCulturalRetriever` (`src/retrieval.py`, dual word+char-ngram BM25+RRF with strict `min_word_bm25` gate) over a general public MENA Wikipedia / `train`-only knowledge base (zero dev/test leakage), and promote ONLY if `tools/compare.py` passes Gate 2 without degrading Precision.

---

## Card 5 — Zero-Overhead Single-Model Adapter Weight Merging (`Iso-C` & `TIES-Merging`)

- **Key Papers**:
  - **Iso-C (Isotropic Merging in Common Subspace, 2025)** & **TIES-Merging** (`arXiv:2306.01708`, NeurIPS 2023): Consolidate multiple same-architecture LoRA adapters trained with different seeds/schedules into **one single merged adapter** at **zero additional inference latency**.
  - `Iso-C` equalizes singular values of the merged low-rank update matrix $\Delta W = \sum_i w_i B_i A_i$ to reduce interference between specialized subspaces; `TIES` resolves sign conflicts and trims low-magnitude noise.
- **Single-Model Action**:
  - Already implemented and unit-tested in `src/merging.py` (`iso_c`, `ties`, `linear`). Train a second 1-epoch `Qwen3-VL-8B` seed (`seed=777`) and merge with `W4` (`seed=42`) via `Iso-C` and `TIES`, verifying against single-model anchor (`0.864283`) via Gate 2 Paired Bootstrap.
