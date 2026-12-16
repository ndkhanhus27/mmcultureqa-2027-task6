"""Independent Red-Team Audit verifying all 4 MMCultureQA competition & evidence gates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assets import load_hf_assets

CLOSED_MODEL_KEYWORDS = ("gpt-4", "gpt-5", "gpt-3.5", "claude-", "gemini-1", "gemini-2", "gemini-3", "o1-", "o3-")
CHECKER = ROOT / "external" / "official_scorer" / "check_format.py"


def audit_workspace(
    repo_root: Path = ROOT,
    submission_zip: Path | None = None,
    split_ids: Path | None = None,
) -> dict[str, Any]:
    assets = load_hf_assets(repo_root / "configs" / "hf_assets.json")
    runs_root = repo_root / "runs"

    # Gate 1: Open-weight & Revision Integrity
    gate1_issues: list[str] = []
    for key, spec in assets.get("adapters", {}).items():
        rev = str(spec.get("revision") or "").strip().lower()
        if not rev or rev == "main":
            gate1_issues.append(f"Adapter {key} uses unpinned/main revision: {rev!r}")

    manifests = sorted(runs_root.rglob("run_manifest.json")) if runs_root.exists() else []
    for mf_path in manifests:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        model_str = json.dumps(mf.get("provenance") or mf.get("config") or {}).lower()
        for bad in CLOSED_MODEL_KEYWORDS:
            if bad in model_str:
                gate1_issues.append(f"Closed-model reference {bad!r} detected in {mf_path}")
        cfg = mf.get("config") or {}
        if cfg.get("ADAPTER_KEY") in {"E1", "E3"} and cfg.get("PRECISION_MODE") not in {None, "fp16_fp32_vision"}:
            gate1_issues.append(f"Non-matching precision for {cfg.get('ADAPTER_KEY')} in {mf_path}")

    gate1_pass = len(gate1_issues) == 0

    # Gate 2: Zero Evaluation Leakage
    gate2_issues: list[str] = []
    for mf_path in manifests:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if mf.get("mode") == "train_lora":
            cfg = mf.get("config") or {}
            split_used = str(cfg.get("TRAIN_SPLIT", "train")).lower()
            if split_used in {"dev", "devtest", "test"}:
                gate2_issues.append(f"Training run {mf_path} used forbidden split {split_used!r}")
    gate2_pass = len(gate2_issues) == 0

    # Gate 3: Submission Format & Coverage
    gate3_issues: list[str] = []
    sub_path = submission_zip or (repo_root / "submissions" / "best_checkpoint" / "prediction.zip")
    if sub_path.exists():
        cmd = [sys.executable, str(CHECKER), "--pred", str(sub_path), "--lang", "en"]
        if split_ids and split_ids.exists():
            cmd += ["--ids", str(split_ids)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or "format OK" not in proc.stdout:
            gate3_issues.append(f"Official format checker failed for {sub_path}: {proc.stdout} {proc.stderr}")
        if "empty" in proc.stdout and "0 empty" not in proc.stdout:
            gate3_issues.append(f"Submission contains empty answers: {proc.stdout}")
    else:
        gate3_issues.append(f"No packaged submission found yet at {sub_path} (expected once Dev-test run completes).")
    gate3_pass = len(gate3_issues) == 0

    # Gate 4: Paper & Citation Traceability
    gate4_issues: list[str] = []
    bib_path = repo_root / "paper" / "custom.bib"
    tex_path = repo_root / "paper" / "main.tex"
    if not bib_path.exists() or "alam2025everydaymmqa" not in bib_path.read_text(encoding="utf-8"):
        gate4_issues.append("Mandatory OASIS BibTeX entry `alam2025everydaymmqa` missing from paper/custom.bib")
    if not tex_path.exists() or "alam2025everydaymmqa" not in tex_path.read_text(encoding="utf-8"):
        gate4_issues.append("Mandatory OASIS citation `alam2025everydaymmqa` not cited in paper/main.tex")
    gate4_pass = len(gate4_issues) == 0

    gates = {
        "Gate_1_OpenWeight_Provenance": {"pass": gate1_pass, "issues": gate1_issues},
        "Gate_2_Zero_Leakage": {"pass": gate2_pass, "issues": gate2_issues},
        "Gate_3_Submission_Format_Coverage": {"pass": gate3_pass, "issues": gate3_issues},
        "Gate_4_Paper_Citation_Traceability": {"pass": gate4_pass, "issues": gate4_issues},
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])
    result = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed_gates": n_pass,
        "total_gates": len(gates),
        "all_pass": n_pass == len(gates),
        "manifests_audited": len(manifests),
        "gates": gates,
    }
    return result


def write_audit_markdown(audit: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Red-Team Audit Report — MMCultureQA SemEval-2027 (Task 2 · `qa_mena_en`)",
        "",
        f"- **Timestamp (UTC)**: `{audit['timestamp_utc']}`",
        f"- **Manifests audited**: `{audit['manifests_audited']}`",
        f"- **Verdict**: **`PASS {audit['passed_gates']}/{audit['total_gates']} Gates`**",
        "",
        "| Gate | Status | Notes |",
        "|---|---|---|",
    ]
    for name, info in audit["gates"].items():
        status = "PASS" if info["pass"] else "FAIL"
        notes = "OK" if not info["issues"] else "; ".join(info["issues"])
        lines.append(f"| `{name}` | **{status}** | {notes} |")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent Red-Team Audit across all 4 gates")
    parser.add_argument("--submission", type=Path, default=None)
    parser.add_argument("--ids", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "RED_TEAM_AUDIT_REPORT.md")
    args = parser.parse_args()

    audit = audit_workspace(ROOT, submission_zip=args.submission, split_ids=args.ids)
    write_audit_markdown(audit, args.out)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"Written report: {args.out}")


if __name__ == "__main__":
    main()
