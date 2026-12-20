# Boundary Conditions & Guardrails (Tier 2 — `single_model_smart_compute`)

- **Architecture Lock (`provenance: user`)**: Strictly **1 single open-weight VLM checkpoint** loaded at inference (`Qwen3-VL-32B-Instruct` BF16 + 1 adapter). Permits 1-model `mmBERT-MBR` (5–8 candidates via `vLLM`/sampling) or selective 2-pass OCR/RAG gated to `<= 15%` items. Permits `train`-only distillation from offline teachers (`W11b`) and online `GRPO`.
- **Active Anchor & Target (`provenance: user`)**: Beat `W5-mbr-qwen3vl32b-only` (`0.870343`), target `>= 0.8745` with PASS Gate 2.
- **GPU & Sprint Budget (`provenance: user`)**: Molab RTX Pro 6000 (96GB) x 2 (`w1`, `w2`); session cap `11.2h`; single job `<= 3.5–4.0h`; Smoke Gate `< 3 min` & VRAM `< 88GB/96GB`; max `4` full-dev evals and `6–8h` wall-clock per sprint.
- **Per-Axis Kill (`provenance: user`)**: 2 consecutive Gate-2 fails on one axis, OR `Delta BERTScore-P < -0.004`, OR `Harm rate > 18%`, OR 2 repeated Smoke Gate OOM/infra failures.
- **Global Stop (`provenance: user`)**: 3 consecutive full-dev Gate-2 fails, OR marginal gain `< +0.0010` after `> 4h` GPU, OR Sprint Budget Cap reached, OR Target (`>= 0.8745`) reached, OR Calendar Freeze (`2027-01-07` devtest / `2027-01-10..31` test).
