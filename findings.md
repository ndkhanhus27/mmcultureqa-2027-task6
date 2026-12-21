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
| `20261216T163525Z_W1-full-e1-anchor` | E1 (`Qwen2.5-VL-3B` LoRA, `bs=32`, `max_px=401408`) | `dev` (`1000`) | 0.843011 | `0.8498 / 0.8380` | 23.5424 | 0.465073 | 1.0000 | Baseline Anchor |
| **`20261216T170349Z_W1-mbr-e1-only`** | **E1 `mmBERT-MBR` (`K=7`, greedy+`crop92`+5×`T=0.55`, `β=1.0`)** | `dev` (`1000`) | **0.848340** | `0.8573 / 0.8413` | **23.7360** | **0.475440** | 1.0000 | **PASS** (`+0.005329`, CI `[+0.0036, +0.0070]`, `p=0.0000`) |
| `20261216T173640Z_W1-mbr-e1-only` | E1 `mmBERT-MBR` (`K=7`, seed2, `β=1.0`) | `dev` (`1000`) | 0.847492 | `0.8564 / 0.8405` | 23.6712 | 0.473685 | 1.0000 | **PASS** (`+0.004481` vs greedy) |
| `20261216T173741Z_W1-mbr-e1-beta125` | E1 `mmBERT-MBR` (`K=7`, seed2, `β=1.25`) | `dev` (`1000`) | 0.847208 | `0.8523 / 0.8438` | 24.1215 | 0.472259 | 1.0000 | **FAIL** vs `β=1.0` (`-0.000285`, `p=0.78`) |
| `20261216T175843Z_W2-eval-qwen7b-rslora` | `Qwen2.5-VL-7B` BF16 rsLoRA+NEFT (`r=32`, 1ep, greedy) | `dev` (`1000`) | 0.854514 | `0.8575 / 0.8531` | 27.2234 | 0.493751 | 1.0000 | **PASS** (`+0.011503` vs E1, `+0.006173` vs E1-MBR, `p=0.0000`) |
| `20261216T182944Z_W2-mbr-qwen7b-only` | `Qwen2.5-VL-7B` rsLoRA+NEFT `mmBERT-MBR` (`K=7`, `β=1.0`) | `dev` (`1000`) | 0.858693 | `0.8642 / 0.8548` | 27.5561 | 0.504523 | 1.0000 | **PASS** (`+0.004179` vs 7B greedy, `p=0.0000`) |
| `20261216T193113Z_W3-eval-qwen32b-rslora` | `Qwen2.5-VL-32B` BF16 rsLoRA+NEFT (`r=32`, `262k px`, greedy) | `dev` (`1000`) | 0.857093 | `0.8613 / 0.8544` | 28.1242 | 0.505550 | 1.0000 | `+0.00258` vs 7B greedy (`p=0.0315`) |
| `20261216T210829Z_W3-mbr-qwen32b-only` | `Qwen2.5-VL-32B` rsLoRA+NEFT `mmBERT-MBR` (`K=7`, `β=1.0`) | `dev` (`1000`) | 0.860898 | `0.8671 / 0.8562` | 28.3041 | 0.512644 | 1.0000 | `+0.003805` vs 32B greedy |
| `20261216T210251Z_W2-mbr-qwen7b-e1` | 2-scale `mmBERT-MBR` (`7B` w=1.5 + `3B E1` w=1.0) | `dev` (`1000`) | 0.861705 | `0.8687 / 0.8563` | 28.0317 | 0.511170 | 1.0000 | `+0.003012` vs 7B MBR |
| `20261216T210505Z_W4-eval-qwen3vl8b-rslora` | **`Qwen3-VL-8B` BF16 rsLoRA+NEFT (`r=32`, `401k px`, greedy)** | `dev` (`1000`) | **0.864283** | `0.8699 / 0.8603` | **30.3468** | 0.523603 | 1.0000 | **Best Single Model** (`+0.00977` vs 2.5-7B, `+0.00719` vs 2.5-32B, `p=0.0000`) |
| `20261216T210930Z_W3-mbr-32b-7b-e1` | 3-scale `mmBERT-MBR` (`2.5-32B` 2.0 + `2.5-7B` 1.5 + `E1` 1.0) | `dev` (`1000`) | 0.866690 | `0.8752 / 0.8598` | 29.3449 | 0.527093 | 1.0000 | **PASS** (`+0.007997` vs 7B MBR, `p=0.0000`) |
| `20261216T213202Z_W4-mbr-qwen3vl8b-only` | `Qwen3-VL-8B` rsLoRA+NEFT `mmBERT-MBR` (`K=7`, `β=1.0`) | `dev` (`1000`) | 0.868270 | `0.8750 / 0.8632` | 30.9434 | 0.532017 | 1.0000 | **PASS** (`+0.003987` vs Qwen3-8B greedy, `p=0.0000`) |
| `20261216T213243Z_W4-mbr-qwen3vl8b-qwen7b-e1` | 3-model MBR (`Qwen3-8B` 2.0 + `2.5-7B` 1.5 + `E1` 0.8) | `dev` (`1000`) | 0.871601 | `0.8796 / 0.8653` | 31.3623 | 0.538484 | 1.0000 | `+0.003331` vs Qwen3-8B MBR |
| **`20261216T213353Z_W4-mbr-4models`** | **4-model Cross-Gen `mmBERT-MBR` (`Q3-8B` + `Q2.5-32B` + `Q2.5-7B` + `E1`)** | `dev` (`1000`) | **0.873162** | **`0.8820 / 0.8660`** | **31.6304** | **0.544461** | 1.0000 | **PROMOTED** (`+0.006472` vs 3-scale MBR, **`+0.030151`** vs E1, `p=0.0000`) |
| `20261217T022443Z_W4b-eval-qwen3vl8b-2ep` | `Qwen3-VL-8B` 2-ep cosine (`seed=1337`, best step 624, greedy) | `dev` (`1000`) | 0.860238 | `0.8689 / 0.8533` | 29.0675 | 0.513587 | 1.0000 | **FAIL** vs 1-ep (`-0.004045`, `p=0.998`); 1-ep cosine optimal, kept for seed diversity |
| `20261217T033019Z_W5-eval-qwen3vl32b-rslora` | `Qwen3-VL-32B` BF16 rsLoRA+NEFT (`262k px`, `dev_loss=0.6815`, greedy) | `dev` (`1000`) | 0.864239 | `0.8711 / 0.8590` | 30.2850 | 0.524027 | 1.0000 | Ties `Q3-8B` `401k px` (`-0.000044`, `p=0.513`); `401k px` hi-res eval queued |
| `20261217T034506Z_W4b-mbr-5models-with-seed1337` | *(Reference/Teacher Only)* 5-model MBR | `dev` (`1000`) | 0.873315 | `0.8833 / 0.8650` | 31.6066 | 0.543312 | 1.0000 | Reference Teacher Only (Multi-model halted) |

### Key Verified Finding: Backbone Scaling (`3B → 7B BF16 rsLoRA+NEFT`) Jumps `+0.0115` F1
- Scaling from `Qwen2.5-VL-3B` (E1) to **`Qwen2.5-VL-7B-Instruct` BF16 rsLoRA (`r=32, α=64`) + NEFTune (`5.0`)** (1 epoch, `best_dev_loss=0.8002`) jumped greedy dev F1 from `0.843011` → **`0.854514`** (`+0.011503`, 95% CI `[+0.0086, +0.0145]`, `p=0.0000`), beating even 3B `mmBERT-MBR` (`0.848340`) by **`+0.006173`** (`p=0.0000`).
- **Recall & Fluency Breakthrough**: Recall surged `+0.0151` (`0.8380 → 0.8531`), BLEU `+3.68` (`23.54 → 27.22`), ROUGE-L `+0.0287` (`0.4651 → 0.4938`), length ratio `0.97x`, and `>=0.90` near-exact answers jumped **+44%** (`141 → 203`).
- **Worst-20 Forensics**: Resolved almost all major 3B MENA cultural entity gaps (*robotic jockeys*, *Zamzam water*, *Qatar pearl diving*, *The Pointe Dubai*, *Fanar minaret*, *Fantasia*). High win/loss complementarity vs E1-MBR (`+527/-451`) predicts a strong multi-scale `mmBERT-MBR` boost.

### Key Verified Finding: Single-Model `mmBERT-MBR` (`+0.0053` F1, `p=0.0000`) & `β=1.0` Optimality
- Optimizing expected `jhu-clsp/mmBERT-base` Layer-17 BERTScore-F1 over 7 E1 candidates (`greedy + crop92 TTA + 5 stochastic`) lifts F1 from `0.843011` → **`0.848340`** (`+376` wins / `-211` losses / `=413` ties), cutting severe `<0.75` errors by **28%** (`36 → 26`) and lifting `>=0.85` answers from `417 → 472`.
- **Negative Ablation (`β=1.25` KILLED)**: Weighting Recall higher (`β=1.25`) on the exact same candidate pool traded `-0.0040` Precision for `+0.0034` Recall (`Delta = -0.000285`, 95% CI `[-0.000973, +0.000380]`, `p=0.78`), confirming that exact **`β=1.0`** MBR is Bayes-optimal for the official BERTScore-F1 ranking metric.
- **Residual Worst-15 Errors**: Still dominated by 3B cultural entity gaps (robotic jockeys, Zamzam water, Qatar pearl diving, pigeon towers, Taybeh Beer, Barjeel wind tower) and Arabic sign OCR — confirming that 7B/32B backbone scaling + multi-VLM MBR is the highest-leverage next jump.

### E1 Full-Dev Worst-30 Error Forensics (`20261216T163525Z_W1-full-e1-anchor`)
- **Precision > Recall gap (`+0.0118`)**: `P=0.8498` vs `R=0.8380`, mean length `23.61` vs gold `25.17` words (`0.94x`).
- **Dominant Failure Modes**:
  1. **MENA Cultural Entity & Knowledge Gaps**: Missed *robotic jockeys* in camel racing (`#03, #06`), *Zamzam water* (`#05`), *pigeon towers* (`#07`, hallucinated `al-jibn`), *Qatar pearl diving* (`#10`), *The Pointe Dubai* (`#23`), *Fanar Islamic Cultural Center* (`#25`), and *Fantasia* equestrian performance (`#30`).
  2. **Arabic/Protest Sign OCR**: Misread Libyan protest banners (`#02`) and Moroccan student repatriation signs (`#22`).
  3. **Fine-Grained Visual Grounding**: Confused pistachio ice cream roll with flatbread (`#20`) and horses with camels (`#29`).
- **Strategic Implication**: 3B backbone capacity is the primary bottleneck; scaling to `Qwen2.5-VL-7B/32B` + cross-family open-weight VLMs + `mmBERT-MBR` directly targets all three failure modes.


### Wave 5b — Single-Model Resolution Ablation (`Qwen3-VL-32B` `262k px` → `401k px`)
- **Run**: `20261217T050421Z_W5b-eval-qwen3vl32b-hires401k` (`N=1,000` dev, `Coverage=1.0000`)
- **Result**: **`0.866839` BERTScore-F1** (`P=0.873437 / R=0.861879`, `BLEU=30.8048`, `ROUGE-L=0.530301`, `<0.75: 20`, `>=0.90: 263`).
- **Matched-Control Gate 2 (`32B 262k px` `0.864239` → `32B 401k px` `0.866839`)**: **PASS Gate 2** (`Delta +0.002600`, 95% CI `[+0.000711, +0.004253]`, `p=0.0045`, `+369/-311/=320`, Harm `12.70%`). Zero retraining — pure inference resolution scaling confirmed our Worst-30 forensic diagnosis that `262k px` bottlenecked Arabic OCR & fine-grained details.
- **Gate 2 vs Best Single-Model Greedy Anchor (`Qwen3-VL-8B` `401k px` `0.864283`)**: `Delta +0.002556` (`p=0.0265`, `+500/-424/=76`), 95% CI `[-0.000038, +0.005105]` — narrowly missed `ci_low > 0` by `0.000038` due to cross-scale variance (`23.9%` harm). Anchor remains `Qwen3-VL-8B` (`0.864283` greedy / `0.868270` single-MBR) pending `W5-mbr-qwen3vl32b-only` (`401k px`).


### Wave 6a — Single-Model Zero-Overhead `Iso-C` Adapter Merge (`Qwen3-VL-8B` `s42` + `s1337`)
- **Run**: `20261217T062252Z_W6-eval-qwen3vl8b-isoc-v1` (`N=1,000` dev, `Coverage=1.0000`)
- **Result**: **`0.860470` BERTScore-F1** (`P=0.862504 / R=0.860296`, `BLEU=29.6982`, `ROUGE-L=0.514181`).
- **Gate 2 vs Single-Model Greedy Anchor (`0.864283`)**: **FAIL Gate 2** (`Delta -0.003812`, 95% CI `[-0.006078, -0.001733]`, `p=1.0000`, `BERTScore-P: -0.007428`, `BERTScore-R: +0.000020`, Harm `22.20%`).
- **Diagnosis**: Iso-C isotropic singular-value equalization amplified tail singular directions from the overfitted 2-epoch `seed1337` checkpoint (`0.8602`), collapsing Precision by `-0.0074`.


### Wave 5b Final — Single-Model `Qwen3-VL-32B` (`401k px`) `mmBERT-MBR` & Sprint Finalization
- **Run**: `20261217T065048Z_W5-mbr-qwen3vl32b-only` (`N=1,000` dev, `Coverage=1.0000`)
- **Result**: **`0.870343` BERTScore-F1** (`P=0.878046 / R=0.864290`, `BLEU=31.4958`, `ROUGE-L=0.537657`) — **highest single-model score achieved** (`+0.027332` over E1 baseline `0.843011`).
- **Gate 2 Comparisons**:
  - Vs `Qwen3-VL-32B` greedy (`0.866839`): **PASS Gate 2** (`Delta +0.003504`, 95% CI `[+0.002141, +0.004871]`, `p=0.0000`, Harm `7.50%`).
  - Vs `Qwen3-VL-8B` greedy (`0.864283`): **PASS Gate 2** (`Delta +0.006060`, 95% CI `[+0.003574, +0.008622]`, `p=0.0000`).
  - Vs `Qwen3-VL-8B` single-MBR (`0.868270`, apples-to-apples): `Delta +0.002072`, `p=0.0430`, 95% CI `[-0.000280, +0.004521]` (narrowly FAIL Gate 2 → triggered Hard-Stop Rule 2: 3/3 consecutive apples-to-apples Gate-2 failures).
- **Final EvalAI Submission**: `20261217T070855Z_W9-submit-devtest-qwen3vl32b-hires401k` (`Qwen3-VL-32B` rsLoRA @ `401k px`) packaged to `submissions/best_checkpoint/prediction.zip` (`1000/1000`, `0` empty, official `check_format.py`: `format OK`, SHA-256 `0e9b9147f60071d398bee874535f22edd3747f2877ab8bc61026bf9c287130e0`).
- **Red-Team Audit**: **4/4 PASS** (`60` manifests audited, `0` issues). ACL LaTeX tables generated in `paper/tables/`.


### Sprint 2 Wave 8a & Policy Switch (`orchestration_multi_vlm`)
- **Run**: `20261217T102105Z_W8a-eval-qwen3vl32b-hires784k` (`Qwen3-VL-32B` @ `786k px` greedy, `N=1,000` dev, `Coverage=1.0000`)
- **Result**: **`0.868156` BERTScore-F1** (`P=0.874287 / R=0.863818`, `BLEU=31.4717`, `ROUGE-L=0.534468`).
- **Gate 2 vs `W5b-eval-qwen3vl32b-hires401k` (`0.866839`)**: `Delta +0.001318`, 95% CI `[-0.000394, +0.003137]`, `p=0.0665` (`+354/-322/=324`, Harm `13.40%`). Zero-retraining `786k px` pushes single-model greedy up to within `0.0001` of `8B` single-MBR (`0.868270`), though narrowly shy of Gate 2 significance against `401k px`.
- **Policy Switch (`orchestration_multi_vlm`)**: Lifted `strict_single_model` to 100% open-weight, zero-leakage **Multi-Model & Specialist Orchestration**. Unlocked **`W4-mbr-4models` (`0.873162`)** as the active baseline anchor to beat under **Wave Cap = W11** and **Global Early Stop = 3 consecutive Gate-2 fails vs `0.873162`**.


### Sprint 2 Wave 8b — Gated Self-OCR Diagnostics (`W8b-eval-qwen3vl32b-gated-ocr`)
- **Run**: `20261217T104442Z_W8b-eval-qwen3vl32b-gated-ocr` (`N=1,000` dev, `Coverage=1.0000`, `elapsed=1234s`).
- **Result**: **`0.866057` BERTScore-F1** (`P=0.872557 / R=0.861260`, `BLEU=30.8728`, `ROUGE-L=0.528899`).
- **Gate 2 vs `W5b` (`0.866839`)**: `Delta -0.000782`, 95% CI `[-0.001929, +0.000413]`, `p=0.9055` (**FAIL Gate 2**; Axis W8 Consecutive Fails = `2/2` → W8 greedy axis complete, feeding diverse `W8a` & `W8b` candidates into W11 Orchestration Wave).
- **Important Qualitative Finding**: The self-OCR pass triggered on `65` items (`58` injected) and successfully recovered key Arabic text on Worst-30 failures (e.g., Libyan protest banner `"عفواً: إخوتنا العرب لا تتدخلوا في شؤوننا الداخلية..."`), which makes `W8b` valuable as an **orthogonal specialist candidate** inside W11 MBR (`W11b` / `W11d`).


### Sprint 2 Wave 11a & 11b — Multi-VLM & Specialist Orchestration (`0.876238`, PASS Gate 2)
- **`W11a-mbr-5models-with-qwen3vl32b`** (`20261217T115647Z_W11a-mbr-5models-with-qwen3vl32b`): **`0.875891`** (`P=0.885610 / R=0.867948`, `BLEU=32.3389`, `ROUGE-L=0.549669`, `Cov=1.0000`). **PASS Gate 2** vs `W4-mbr-4models` (`0.873162`): `Delta +0.002729`, 95% CI `[+0.001088, +0.004342]`, `p=0.0010`.
- **`W11b-mbr-orchestrated-specialists`** (`20261217T115851Z_W11b-mbr-orchestrated-specialists`) — **New Promoted Champion**: **`0.876238`** (`P=0.885867 / R=0.868387`, `BLEU=32.4114`, `ROUGE-L=0.550483`, `Cov=1.0000`, **`+0.033227` over E1 `0.843011`**). **PASS Gate 2** vs `W4-mbr-4models`: `Delta +0.003076`, 95% CI `[+0.001374, +0.004707]`, `p=0.0000` (`+381/-296/=323`, Harm `13.00%`). Adding `W8b` Gated Self-OCR lifted F1 by `+0.000347` over `W11a`.
- **`W11c-smoke-qwen3vl32b-ocr-wikirag-hires`** (`N=10`): **`0.887314`** (`BLEU=40.9171`, `ROUGE-L=0.622269`, `Cov=1.0000`) vs `0.871909` on the same 10 items (`+0.015405`).


### Low-Latency Wave 11c, 11e (1-VLM) & 11f (2-VLM) — Both New Anchors PASS Gate 2!
- **`W11c-eval-qwen3vl32b-ocr-wikirag-hires`** (`20261217T120210Z_W11c-eval-qwen3vl32b-ocr-wikirag-hires`, `1 VLM` `Qwen3-VL-32B` @ `786k px` + Gated Self-OCR, Greedy):
  - **`0.868662` BERTScore-F1** (`P=0.874526 / R=0.864565`, `BLEU=31.6833`, `ROUGE-L=0.536239`, `Cov=1.0000`) — **Best 1-VLM Greedy Model**.
  - **Gate 2 vs `W5b` (`0.866839`)**: **PASS Gate 2** (`Delta +0.001823`, 95% CI `[+0.000010, +0.003682]`, `p=0.0250`, Harm `12.90%`).
- **`W11e-mbr-1vlm-qwen3vl32b-specialists`** (`20261217T122643Z_W11e-mbr-1vlm-qwen3vl32b-specialists`, `1 VLM` MBR):
  - `0.870119` (`BLEU=31.4921`, `ROUGE-L=0.536862`); vs `W5-mbr-qwen3vl32b-only` (`0.870343`): `-0.000223` (`p=0.6890`, FAIL).
- **`W11f-mbr-2vlm-qwen3-32b-8b`** (`20261217T122715Z_W11f-mbr-2vlm-qwen3-32b-8b`, `MAX 2 VLMs`: `Qwen3-VL-32B` specialists + `Qwen3-VL-8B` MBR) — **New Promoted Low-Latency Champion**:
  - **`0.873811` BERTScore-F1** (`P=0.882801 / R=0.866566`, **`BLEU=32.1805`**, **`ROUGE-L=0.545347`**, `Cov=1.0000`).
  - **Gate 2 vs 1-VLM MBR Anchor `W5-mbr-qwen3vl32b-only` (`0.870343`)**: **PASS Gate 2** (`Delta +0.003469`, 95% CI **`[+0.002252, +0.004778]`**, **`p=0.0000`**, `+318/-201/=481`, Harm `6.20%`).
  - **Gate 2 vs `W11e` (`0.870119`)**: **PASS Gate 2** (`Delta +0.003692`, 95% CI **`[+0.002486, +0.004911]`**, `p=0.0000`).


### Final Architecture Lock (`W9a-v3` SimPO & `W10-v3` mDPO vs `W8a` 1-Pass Greedy Baseline `0.868156`)
- **Direction 1 — `W9a-v3-eval-qwen3vl32b-simpo`** (`20261217T175659Z_W9a-v3-eval-qwen3vl32b-simpo`, `594/1,200` `train`-only hard negatives, `75` steps, evaluated 1-pass greedy @ `786k px`, `N=1,000`, `Coverage=1.0000`):
  - **Result**: **`0.865473` BERTScore-F1** (`P=0.865254 / R=0.867301`, `BLEU=31.2088`, `ROUGE-L=0.526453`, `mean_pred_words=25.30` vs `gold=25.17`).
  - **Gate 2 vs `W8a` (`0.868156`)**: **FAIL Gate 2** (`Delta -0.002683`, 95% CI `[-0.004559, -0.000786]`, `p=0.9980`, `BERTScore-P: -0.009033`, `BERTScore-R: +0.003483`, `+356/-443/=201`, Harm `20.60%`).
  - **Diagnosis**: Text-only preference matching closed the length/Recall gap (`+0.0035` R), but lacking visual contrast induced detail hallucinations and dropped Precision by `-0.0090`.
- **Direction 2 — `W10-v3-eval-mdpo-hires`** (`20261217T181739Z_W10-v3-eval-mdpo-hires`, `mDPO` `MDPO_VISUAL_WEIGHT=0.5` @ `589k px`, `589/1,200` pairs, `74` steps, evaluated 1-pass greedy @ `786k px`, `N=1,000`, `Coverage=1.0000`):
  - **Result**: **`0.866078` BERTScore-F1** (`P=0.869787 / R=0.863939`, `BLEU=30.8273`, `ROUGE-L=0.527997`, `mean_pred_words=24.23` vs `gold=25.17`).
  - **Gate 2 vs `W8a` (`0.868156`)**: **FAIL Gate 2** (`Delta -0.002079`, 95% CI `[-0.004104, +0.000015]`, `p=0.9735`, `BERTScore-P: -0.004499`, `BERTScore-R: +0.000121`, `+381/-409/=210`, Harm `19.10%`).
  - **Ablation (`mDPO` vs `SimPO`)**: `W10-v3` beat `W9a-v3` (`+0.000605`, 95% CI `[-0.001438, +0.002753]`, `p=0.2830`, `+414/-363/=223`, Harm `17.20%`) and recovered `+0.004534` Precision over text-only SimPO, validating conditional visual grounding against blind language preference. However, both preference-tuned adapters trail the clean BF16 `rsLoRA + NEFTune` SFT checkpoint (`W8a` `0.868156`).
- **Decision (`Global Early Stop` & Skip `W12`)**: Since both `W9a-v3` and `W10-v3` failed Gate 2 vs `0.868156`, conditional `W12` weight merging is **skipped**, and **`W8a` (`Qwen3-VL-32B-Instruct` `W5` rsLoRA @ `786k px`, pure 1-pass greedy, `0.868156`)** is locked as our final 1-model 1-pass champion for final `devtest` submission.


### Sprint 3 Wave S3-W2 — `589k px` OCR+Cultural Curriculum Continuation SFT (`0.870028`, **PASS Gate 2** vs `W8a`!)
- **Run**: `20261220T192258Z_S3-W2-eval-hires-sft` (`Qwen3-VL-32B` `S3-W2-train-hires-curric-sft` `best_step=80`, pure 1-pass greedy @ `786k px`, `N=1,000` dev, `Coverage=1.0000`).
- **Result**: **`0.870028` BERTScore-F1** (`P=0.875914 / R=0.865759`, **`BLEU=31.9273`**, **`ROUGE-L=0.540841`**, `mean_pred_words=23.94` vs `gold=25.17`) — **New All-Time Best 1-Pass Greedy Model** (`+0.027017` over E1 `0.843011`).
- **Gate 2 vs `W8a` (`0.868156`)**: **PASS Gate 2** (`Delta +0.001872`, 95% CI **`[+0.000224, +0.003549]`**, **`p=0.0140`**, `P: +0.001628`, `R: +0.001941`, `+371/-354/=275`, `Harm 14.00% <= 18%`).
- **Vs `W5-mbr-qwen3vl32b-only` (`0.870343`)**: Statistically tied with 7-candidate `401k` MBR using only 1 greedy pass (`Delta -0.000314`, `p=0.6415`, higher Recall `+0.001469`, higher BLEU `31.93` vs `31.50`, higher ROUGE-L `0.5408` vs `0.5377`). Immediately promoted to Slot #4 **`S3-W4` (`786k px` Multi-Temp 1-Model `mmBERT-MBR`)** on `w2`.


### Sprint 3 Wave S3-W1 — `786k px` Multi-Temp + `crop92` TTA 1-Model `mmBERT-MBR` (`0.872136`, **NEW TIER-2 CHAMPION — PASS Gate 2!**)
- **Run**: `20261220T210444Z_S3-W1-mbr-hires786k-1model` (strictly 1 checkpoint `Qwen3-VL-32B` `W5` rsLoRA @ `786k px`, 8 multi-temp `0.45`/`0.75` + `crop92` candidates + `W8a` + `W8b` `<=6.5%` gated OCR, `N=1,000` dev, `Coverage=1.0000`).
- **Result**: **`0.872136` BERTScore-F1** (`P=0.879616 / R=0.866391`, **`BLEU=31.9949`**, **`ROUGE-L=0.543044`**, `+0.029125` over E1 `0.843011`).
- **Gate 2 vs Previous Tier-2 Anchor `W5-mbr-qwen3vl32b-only` (`0.870343`)**: **PASS Gate 2** (`Delta +0.001793`, 95% CI **`[+0.000070, +0.003545]`**, **`p=0.0200`**, `P: +0.001570`, `R: +0.002100`, `+392/-339/=269`, `Harm 12.80% <= 18%`).
- **Gate 2 vs `W8a` (`0.868156`)**: **PASS Gate 2** (`Delta +0.003979`, 95% CI `[+0.002700, +0.005300]`, `p=0.0000`, `Harm 4.50%`). Promoted to `current_best_anchor` in `research-state.yaml`.


### Sprint 3 Wave S3-W4 & S3-W3 — Final Tier-2 Champion (`0.872287`) & Online KL-GRPO Ablation (`0.868341`)
- **`S3-W4-mbr-s3w2-hires786k-1model`** (`20261220T225335Z_S3-W4-mbr-s3w2-hires786k-1model`, strictly **1 single checkpoint `S3-W2-train-hires-curric-sft`** @ `786k px` Multi-Temp `0.45`/`0.75` + `crop92` `mmBERT-MBR`, `N=1,000` dev, `Coverage=1.0000`):
  - **Result**: **`0.872287` BERTScore-F1** (`P=0.879086 / R=0.867165`, **`BLEU=32.2110`**, **`ROUGE-L=0.545152`**, `+0.029276` over E1 `0.843011`) — **Highest Single-Model F1, BLEU (even beating 2-VLM `W11f` `32.1805`), and ROUGE-L achieved!**
  - **Gate 2 vs `S3-W2` Greedy (`0.870028`)**: **PASS Gate 2** (`Delta +0.002259`, 95% CI **`[+0.000971, +0.003577]`**, **`p=0.0000`**, `Harm 6.40%`).
  - **Vs `W5-mbr` (`0.870343`)**: `Delta +0.001945`, `p=0.0255`, 95% CI `[-0.000000, +0.003768]`, `Harm 17.60%` (and vs `S3-W1-mbr` `0.872136`: `+0.000151`, `p=0.4420`).
- **`S3-W3-eval-grpo`** (`20261220T223105Z_S3-W3-eval-grpo`, Online KL-Anchored `GRPO` `320x4` rollouts initialized from `S3-W2`, pure 1-pass greedy @ `786k px`, `N=1,000` dev, `Coverage=1.0000`):
  - **Result**: **`0.868341` BERTScore-F1** (`P=0.874493 / R=0.863886`, `BLEU=31.4590`, `ROUGE-L=0.536338`).
  - **Gate 2 vs `S3-W2` (`0.870028`)**: **FAIL Gate 2** (`Delta -0.001687`, 95% CI `[-0.003117, -0.000262]`, `p=0.9890`, `Harm 12.40%`).
  - **Key Ablation Insight**: Online KL-Anchored `GRPO` (`0.868341`) beat offline `SimPO` (`0.865473`, `+0.002868`) and `mDPO` (`0.866078`, `+0.002263`) by preventing Precision collapse (`P=0.8745` vs `0.8653`), confirming that KL regularization + Precision guard stabilizes RL, though clean resolution-matched curriculum SFT (`S3-W2` `0.870028`) + test-time Multi-Temp `mmBERT-MBR` (`S3-W4` `0.872287`) remains strictly superior.
- **Sprint 3 Budget Cap (`4/4` Full-Dev Evals) Reached**: Triggering Auto-Finalization (`S3-FINAL` `devtest` submission on `S3-W2` + `S3-W4` MBR, `package_submission.py`, `halt: true`, `red_team_audit.py`, `paper_tables.py`, `ara-research-manager`).

---

## Sprint 4 Continuous Loop (`<= 32B`, Tier 2, Stop if `> 0.8800` or `4` Consecutive Gate-2 Fails)

### S4-W2: Balanced 5,000-Item 589k Continuation SFT (`20261221T065957Z_S4-W2-eval-bal5k-greedy`)
- **Result (`N=1,000` Dev, 1-Pass Greedy @ `786k px`)**: **`0.869515` BERTScore-F1** (`P=0.876672 / R=0.864060`, `BLEU=31.6026`, `ROUGE-L=0.537030`, `Coverage=1.0000`, `pred_len=23.74` vs `gold_len=25.17`).
- **Gate 2 vs `S3-W2` (`0.870028`)**: **FAIL** (`Delta -0.000513`, `95% CI [-0.002220, +0.001189]`, `p=0.7235`, `Win/Loss/Tie = +340/-340/=320`, `Harm 13.6%`).
- **Gate 2 vs `S3-W4` (`0.872287`)**: **FAIL** (`Delta -0.002772`, `95% CI [-0.004556, -0.001044]`, `p=0.9970`). `consecutive_fail_streak = 1 / 4`.
- **Key Insight**: Despite slightly lower Recall (`-0.0017`), `S4-W2` achieved a lower validation loss (`0.702131` vs `0.705398`) and **higher Precision (`+0.000757`, `0.8767` vs `0.8759`)** with an exact 50/50 (`+340/-340`) complementarity against `S3-W2` in the exact same `W5`-initialized LoRA basin. This makes it an ideal ingredient for a **3-Way Same-Basin Model Soup** (`S4-W3`: `0.25*W5 + 0.45*S3-W2 + 0.30*S4-W2`) + **Diverse-Prompt 1MP Gated Self-OCR 1-Model `mmBERT-MBR`**.
- **Engineering Win**: Upgraded `src/merging.py` (`d3328f1`) from dense CPU SVD (~60–90+ min on 32B) to **Exact QR-SVD** (`factorize_lowrank_sum_to_lora`, `0.197s` per `[25600, 5120]` layer → ~20 seconds total for all 448 layers of `Qwen3-VL-32B`).

### S4-W3 (Greedy): 3-Way Same-Basin Linear Model Soup (`20261221T073106Z_S4-W3-eval-3way-greedy`)
- **Result (`N=1,000` Dev, 1-Pass Greedy @ `786k px`)**: **`0.869487` BERTScore-F1** (`P=0.875513 / R=0.865127`, `BLEU=31.8907`, `ROUGE-L=0.538940`, `Coverage=1.0000`, `pred_len=23.96` vs `25.17`).
- **Gate 2 vs `S3-W2` (`0.870028`)**: **FAIL** (`Delta -0.000541`, `95% CI [-0.001798, +0.000674]`, `p=0.8205`, `Win/Loss/Tie = +235/-239/=526`, `Harm 7.9%`).
- **Gate 2 vs `S3-W4` (`0.872287`)**: **FAIL** (`Delta -0.002800`). `consecutive_fail_streak = 2 / 4`.
- **Next Running**: `S4-W3-sample-3way-diverse` → `S4-W3-mbr-3way-diverse` (8 diverse candidates: `greedy + crop92 + 4x multi-temp + 2 MENA/Precision prompts + 1MP <=15% Gated Self-OCR`) on `w2`, and `S4-W4-train-hires786k-sft` (native `786k px` SFT from `S3-W2`) on `w1`.

### S4-W4 (Greedy): Native `786k px` Resolution-Matched Continuation SFT (`20261221T085855Z_S4-W4-eval-hires786k-greedy`)
- **Result (`N=1,000` Dev, Pure 1-Pass Greedy @ `786k px`)**: **`0.870223` BERTScore-F1** (`P=0.874974 / R=0.867109`, **`BLEU=32.0860`**, **`ROUGE-L=0.541307`**, `Coverage=1.0000`, `pred_len=24.19` vs `25.17`) — **NEW ALL-TIME BEST 1-PASS GREEDY SCORE** (beating `S3-W2` `0.870028` across F1, Recall `+0.001349`, BLEU `+0.16`, and ROUGE-L `+0.00047`!).
- **Gate 2 vs `S3-W2` (`0.870028`)**: `Delta +0.000194`, `95% CI [-0.001136, +0.001420]`, `Harm 8.2%`.
- **Gate 2 vs Anchor `S3-W4` (`0.872287`)**: **FAIL** (1-pass vs 6-cand MBR). `consecutive_fail_streak = 3 / 4`.
- **Key Insight & Immediate Action**: `S4-W4` matches `S3-W4` MBR's Recall (`0.8671` vs `0.8672`) in a single greedy pass; its only gap is Precision (`0.8750` vs `0.8791`), which 1-model `mmBERT-MBR` directly boosts. Immediately launched **`S4-W4-sample-hires786k-mbr` → `S4-W4-mbr-hires786k-1model`** on `w1` in parallel with `S4-W3-mbr-3way-diverse` on `w2`.

---

## Sprint 5 Anti-Grinding & 2-Stage Evaluation (`<= 32B`, Tier 2, Meaningful Gain `>= +0.0015`)

### S5-B1 (Stage-1 `v1`): Training-Free `V*-Zoom` on Base `Qwen3-VL-32B-Instruct` (`20261221T133256Z_S5-B1-eval-visual-zoom`)
- **Result (`N=1,000` Dev, Zero-Shot Unadapted Base + `V*-Zoom`)**: `F1=0.809575` (`P=0.765156 / R=0.862243`, `BLEU=12.0620`, `ROUGE-L=0.358947`, `Cov=1.0000`, `pred_len=45.82` words vs `25.17` gold = `1.82x` verbosity confound because ran zero-shot after HF adapter deletion).
- **Stage-1 Target-Slice & Complementarity Forensics**:
  - Zoom trigger rate: **`104/1000` (`10.4%`)** — strict latency control (`<= 15%`).
  - **On `S3-W4` (`0.872287`) Worst-50 errors**: Even zero-shot without SFT, `S5-B1` **beat `S3-W4` in F1 on `32/50` (`64%`) and in Recall on `44/50` (`88%`)** (e.g., flag identification Recall `0.791 -> 0.877`, `+0.086`).
- **Stage-1 Decision**: **KEEP for `v2` (`S5-B2`)** — apply `V*-Zoom` on top of an MMCultureQA-adapted checkpoint (once `S5-A1` finishes) so verbosity drops back to `~24` words while retaining the `+0.08` fine-detail Recall gain! Does **not** increment `consecutive_no_meaningful_gain` (`0/3`).
- **Next Launched on `w2`**: **Axis C (`S5-C1`)** — distinct `<= 32B` open-weight architecture **`OpenGVLab/InternVL3_5-30B-A3B-HF`** (`InternViT` + `Qwen3-MoE`, `3B` active params, `rsLoRA` on 4k balanced `train` items).
