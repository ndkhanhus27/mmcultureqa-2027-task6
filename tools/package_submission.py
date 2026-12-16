"""Package and validate an EvalAI submission using the official MMCultureQA format checker."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assets import sha256_file

CHECKER = ROOT / "external" / "official_scorer" / "check_format.py"


def package_submission(
    pred_path: Path,
    out_dir: Path,
    ids_path: Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    clean_rows = [{"id": str(r["id"]).strip(), "answer": str(r.get("answer", "")).strip()} for r in rows]

    out_jsonl = out_dir / "prediction.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_rows) + "\n",
        encoding="utf-8",
    )

    out_zip = out_dir / "prediction.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_jsonl, arcname="prediction.jsonl")

    cmd = [sys.executable, str(CHECKER), "--pred", str(out_zip), "--lang", lang]
    if ids_path is not None:
        cmd += ["--ids", str(ids_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Official format checker failed:\n{proc.stdout}\n{proc.stderr}")

    manifest = {
        "source_predictions": str(pred_path),
        "prediction_jsonl": str(out_jsonl),
        "prediction_zip": str(out_zip),
        "zip_sha256": sha256_file(out_zip),
        "n_rows": len(clean_rows),
        "n_empty": sum(1 for r in clean_rows if not r["answer"]),
        "lang": lang,
        "ids_checked": str(ids_path) if ids_path else None,
        "checker_output": proc.stdout.strip(),
    }
    (out_dir / "submission_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package & verify EvalAI Task 2 submission")
    parser.add_argument("--pred", required=True, type=Path, help="Input predictions.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="Output directory (e.g. submissions/best_checkpoint)")
    parser.add_argument("--ids", type=Path, default=None, help="Split parquet/jsonl file (e.g. devtest_en.parquet)")
    parser.add_argument("--lang", default="en")
    args = parser.parse_args()

    manifest = package_submission(args.pred, args.out, ids_path=args.ids, lang=args.lang)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
