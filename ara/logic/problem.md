# Problem Definition & Error Taxonomy (`qa_mena_en`)

- **Competition**: SemEval-2027 Task 6 (MMCultureQA), Task 2 Textual Visual QA (`qa_mena_en`), dataset `QCRI/MMCQA-SemEval27` (`10,000` train / `1,000` dev / `1,000` devtest).
- **Metric**: Primary ranking via `jhu-clsp/mmBERT-base` Layer-17 **BERTScore-F1** (`Coverage == 1.0`). F1 is highly sensitive to the Precision/Recall balance against concise explanatory gold answers (~`25.2` words).
- **Residual Error Modes Identified via Worst-30 Forensics**:
  1. **Arabic / French Scene & Book OCR**: Small or stylized Arabic/French text on book covers, banners, and facades degrades under low image resolution.
  2. **Long-Tail MENA Cultural Entity Gaps**: Visual confusion across region-specific landmarks, traditions, and artifacts (e.g., Al Masmak vs Al Zubarah, Dubai vs Doha, pigeon towers vs granaries, Tanoura, Fantasia, Ctesiphon).
  3. **Precision-Recall Calibration**: Over-elaborate or hallucinated details drop Precision faster than Recall gains (observed in `W9a-v3` SimPO).
