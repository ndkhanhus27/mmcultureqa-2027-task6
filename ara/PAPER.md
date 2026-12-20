# MMCultureQA (SemEval-2027 Task 6 · `qa_mena_en`) — Agent-Native Research Artifact (ARA)

Root manifest indexing the structured research layers maintained by `ara-research-manager` and audited by `rigor-reviewer`.

- **Logic (`ara/logic/`)**:
  - [problem.md](logic/problem.md) — Task definition, `mmBERT` Layer-17 metric dynamics, and residual error taxonomy.
  - [claims.md](logic/claims.md) — Falsifiable experimental claims linked to verified `runs/<run_id>` evidence.
  - [solution/constraints.md](logic/solution/constraints.md) — Locked Tier-2 (`single_model_smart_compute`) architecture, GPU budget, and stopping guardrails.
- **Trace (`ara/trace/`)**:
  - [exploration_tree.yaml](trace/exploration_tree.yaml) — Research DAG of decisions, experiments, dead ends, and pivots.
  - [sessions/session_index.yaml](trace/sessions/session_index.yaml) — Master session index.
- **Evidence**: Raw per-sample CSVs, `scores.json`, and `run_manifest.json` live in `runs/` (and `paper/tables/`).
