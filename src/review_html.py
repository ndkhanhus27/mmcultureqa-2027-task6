"""Generate offline interactive HTML review report for error forensics."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def build_review_html(
    run_id: str,
    scores_payload: dict[str, Any],
    per_sample: list[dict[str, Any]],
    raw_by_id: dict[str, dict[str, Any]] | None = None,
    out_path: Path | None = None,
    max_rows: int = 1000,
) -> str:
    raw_by_id = raw_by_id or {}
    sorted_rows = sorted(per_sample, key=lambda r: float(r.get("BERTScore-F1", 0.0)))[:max_rows]
    metrics = scores_payload.get("metrics", {})

    rows_html: list[str] = []
    for idx, row in enumerate(sorted_rows, 1):
        rid = str(row["id"])
        raw_info = raw_by_id.get(rid, {})
        parse_status = str(raw_info.get("parse_status", ""))
        raw_out = str(raw_info.get("raw_output", ""))
        hit_limit = bool(raw_info.get("hit_token_limit", False))
        f1 = float(row.get("BERTScore-F1", 0.0))
        badge_cls = "bad" if f1 < 0.75 else ("mid" if f1 < 0.85 else "good")
        img_rel = str(row.get("image", ""))
        img_tag = (
            f'<img src="{html.escape(img_rel)}" loading="lazy" alt="{html.escape(rid)}" '
            f'onerror="this.style.display=\'none\'">'
            if img_rel
            else ""
        )
        extra_meta = ""
        if parse_status:
            extra_meta += f"<div class='meta'>parse: <b>{html.escape(parse_status)}</b>"
            if hit_limit:
                extra_meta += " <span class='warn'>TOKEN_LIMIT</span>"
            extra_meta += "</div>"
        raw_block = (
            f"<details><summary>Raw output</summary><pre>{html.escape(raw_out)}</pre></details>"
            if raw_out
            else ""
        )
        rows_html.append(
            f"""
            <tr data-f1="{f1:.4f}" data-status="{html.escape(parse_status)}" data-country="{html.escape(str(row.get('country', '')))}">
              <td>{idx}<br><small>{html.escape(rid)}</small><br><span class="pill {badge_cls}">F1 {f1:.4f}</span>
                  <div class="meta">P {float(row.get('BERTScore-P', 0.0)):.3f} / R {float(row.get('BERTScore-R', 0.0)):.3f}</div>
                  <div class="meta">words {row.get('pred_words', 0)}/{row.get('gold_words', 0)}</div>
                  {extra_meta}
              </td>
              <td class="imgcell">{img_tag}</td>
              <td><b>Q:</b> {html.escape(str(row.get('question', '')))}<br>
                  <div class="meta">{html.escape(str(row.get('country', '?')))} · {html.escape(str(row.get('category', '?')))}</div></td>
              <td>{html.escape(str(row.get('reference', '')))}</td>
              <td>{html.escape(str(row.get('prediction', '')))}{raw_block}</td>
            </tr>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Review · {html.escape(run_id)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  h1 {{ margin-bottom: 6px; }}
  .summary {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 14px 0 18px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; min-width: 130px; }}
  .card b {{ display: block; font-size: 1.2rem; margin-top: 2px; }}
  .controls {{ margin-bottom: 12px; display: flex; gap: 10px; align-items: center; }}
  input {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; width: 320px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; vertical-align: top; text-align: left; }}
  th {{ background: #f1f5f9; position: sticky; top: 0; }}
  .imgcell img {{ max-width: 150px; max-height: 120px; border-radius: 4px; object-fit: cover; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-weight: 600; font-size: 12px; }}
  .pill.bad {{ background: #fee2e2; color: #991b1b; }}
  .pill.mid {{ background: #fef3c7; color: #92400e; }}
  .pill.good {{ background: #dcfce7; color: #166534; }}
  .meta {{ color: #64748b; font-size: 11px; margin-top: 3px; }}
  .warn {{ background: #dc2626; color: #fff; padding: 1px 4px; border-radius: 3px; font-size: 10px; }}
  pre {{ white-space: pre-wrap; background: #f8fafc; padding: 6px; border-radius: 4px; font-size: 11px; max-width: 420px; }}
</style>
</head>
<body>
  <h1>MMCultureQA Error Forensics · {html.escape(run_id)}</h1>
  <div class="summary">
    <div class="card">BERTScore-F1<b>{metrics.get('BERTScore-F1', 0):.6f}</b></div>
    <div class="card">BERTScore-P<b>{metrics.get('BERTScore-P', 0):.6f}</b></div>
    <div class="card">BERTScore-R<b>{metrics.get('BERTScore-R', 0):.6f}</b></div>
    <div class="card">BLEU<b>{metrics.get('BLEU', 0):.4f}</b></div>
    <div class="card">ROUGE-L<b>{metrics.get('ROUGE-L', 0):.6f}</b></div>
    <div class="card">Coverage<b>{metrics.get('Coverage', 0):.4f}</b></div>
    <div class="card">Items<b>{scores_payload.get('n_items', len(per_sample))}</b></div>
  </div>
  <div class="controls">
    <input id="q" placeholder="Filter by ID, text, country, parse status..." oninput="filterRows()">
    <span id="cnt">{len(sorted_rows)} rows (sorted worst F1 first)</span>
  </div>
  <table>
    <thead>
      <tr>
        <th style="width:120px">Score / ID</th>
        <th style="width:160px">Image</th>
        <th style="width:24%">Question</th>
        <th style="width:26%">Reference</th>
        <th>Prediction</th>
      </tr>
    </thead>
    <tbody id="tb">
      {''.join(rows_html)}
    </tbody>
  </table>
<script>
function filterRows() {{
  const q = document.getElementById('q').value.toLowerCase();
  const rows = document.querySelectorAll('#tb tr');
  let shown = 0;
  for (const tr of rows) {{
    const ok = !q || tr.innerText.toLowerCase().includes(q);
    tr.style.display = ok ? '' : 'none';
    if (ok) shown++;
  }}
  document.getElementById('cnt').innerText = shown + ' rows shown';
}}
</script>
</body>
</html>
"""
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
    return doc


def load_raw_index(raw_jsonl_path: Path) -> dict[str, dict[str, Any]]:
    if not raw_jsonl_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in raw_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out[str(obj["id"])] = obj
    return out
