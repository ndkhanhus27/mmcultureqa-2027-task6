"""Unit tests for LoRA merging (Linear/TIES/Iso-C), gated retrieval, pull_results, Red-Team audit, and paper tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.merging import (
    compute_delta_weight,
    factorize_delta_to_lora,
    factorize_lowrank_sum_to_lora,
    grassmann_subspace_similarity,
    merge_deltas_iso_c,
    merge_deltas_linear,
    merge_deltas_ties,
)
from src.retrieval import GatedCulturalRetriever, format_gated_context
from src.vlm_runner import _cosine_lr
from tools.paper_tables import generate_country_breakdown_tex, generate_main_results_tex
from tools.pull_results import pull_from_gdrive, rebuild_results_csv
from tools.red_team_audit import audit_workspace, write_audit_markdown


def test_lora_merging_linear_ties_isoc_and_grassmann() -> None:
    rng = np.random.default_rng(7)
    a1 = rng.normal(size=(4, 12))
    b1 = rng.normal(size=(10, 4))
    a2 = rng.normal(size=(4, 12))
    b2 = rng.normal(size=(10, 4))

    d1 = compute_delta_weight(a1, b1, alpha=8.0, rank=4, use_rslora=True)
    d2 = compute_delta_weight(a2, b2, alpha=8.0, rank=4, use_rslora=True)

    d_lin = merge_deltas_linear([d1, d2], weights=[0.5, 0.5])
    assert np.allclose(d_lin, 0.5 * d1 + 0.5 * d2)

    d_ties = merge_deltas_ties([d1, d2], density=0.6)
    assert d_ties.shape == d1.shape

    d_iso, diag = merge_deltas_iso_c([d1, d2], out_rank=6, norm_preserve=False)
    assert diag["condition_after"] == 1.0
    assert diag["effective_rank"] == 6.0
    svs = np.linalg.svd(d_iso, compute_uv=False)[:6]
    assert np.allclose(svs, svs[0], atol=1e-5)

    a_out, b_out, f_stats = factorize_delta_to_lora(d_iso, out_rank=6, out_alpha=12.0, use_rslora=True)
    rebuilt = compute_delta_weight(a_out, b_out, alpha=12.0, rank=6, use_rslora=True)
    assert np.allclose(rebuilt, d_iso, atol=1e-4)
    assert f_stats["retained_energy"] == 1.0

    # Grassmann self-similarity is 1.0
    assert grassmann_subspace_similarity(d1, d1, rank=4) == 1.0

    # Exact QR-SVD equivalence with dense SVD for linear (with rank truncation)
    a_qr, b_qr, stats_qr = factorize_lowrank_sum_to_lora(
        lora_as=[a1, a2],
        lora_bs=[b1, b2],
        alphas=[8.0, 8.0],
        ranks=[4, 4],
        use_rsloras=[True, True],
        out_rank=4,
        out_alpha=8.0,
        out_use_rslora=True,
        weights=[0.5, 0.5],
        iso_c=False,
    )
    a_dense, b_dense, stats_dense = factorize_delta_to_lora(
        d_lin, out_rank=4, out_alpha=8.0, use_rslora=True
    )
    rebuilt_qr = compute_delta_weight(a_qr, b_qr, alpha=8.0, rank=4, use_rslora=True)
    rebuilt_dense = compute_delta_weight(a_dense, b_dense, alpha=8.0, rank=4, use_rslora=True)
    assert np.allclose(rebuilt_qr, rebuilt_dense, atol=1e-4)
    assert abs(stats_qr["retained_energy"] - stats_dense["retained_energy"]) < 1e-5

    # Exact QR-SVD equivalence with dense SVD for iso_c
    a_iso_qr, b_iso_qr, stats_iso_qr = factorize_lowrank_sum_to_lora(
        lora_as=[a1, a2],
        lora_bs=[b1, b2],
        alphas=[8.0, 8.0],
        ranks=[4, 4],
        use_rsloras=[True, True],
        out_rank=6,
        out_alpha=12.0,
        out_use_rslora=True,
        weights=[0.5, 0.5],
        iso_c=True,
        norm_preserve=False,
    )
    rebuilt_iso_qr = compute_delta_weight(a_iso_qr, b_iso_qr, alpha=12.0, rank=6, use_rslora=True)
    assert np.allclose(rebuilt_iso_qr, d_iso, atol=1e-4)
    assert stats_iso_qr["condition_after"] == 1.0
    assert stats_iso_qr["retained_energy"] == 1.0


def test_gated_cultural_retriever_blocks_low_relevance_and_excludes_self() -> None:
    passages = [
        {"id": "p1", "title": "National Museum of Qatar", "country": "Qatar", "text": "Designed by Jean Nouvel inspired by the desert rose crystal in Doha."},
        {"id": "p2", "title": "Koshari", "country": "Egypt", "text": "Egyptian national dish made of rice, macaroni, lentils, chickpeas, and spiced tomato sauce."},
        {"id": "p3", "title": "Petra", "country": "Jordan", "text": "Ancient Nabataean rock-cut city famous for Al-Khazneh Treasury."},
    ]
    retriever = GatedCulturalRetriever(passages)

    hits = retriever.retrieve("What inspired the design of the National Museum of Qatar?", top_k=1, min_word_bm25=2.0)
    assert len(hits) == 1
    assert hits[0]["id"] == "p1"
    ctx = format_gated_context(hits)
    assert "National Museum of Qatar" in ctx

    # Self-exclusion during training retrieval
    hits_excl = retriever.retrieve("National Museum of Qatar desert rose", top_k=1, min_word_bm25=0.1, exclude_id="p1")
    assert all(h["id"] != "p1" for h in hits_excl)

    # Relevance gate blocks unrelated query (protects BERTScore Precision)
    no_hits = retriever.retrieve("quantum superconducting qubit lattice", top_k=1, min_word_bm25=2.0)
    assert no_hits == []
    assert format_gated_context(no_hits) == ""


def test_cosine_lr_schedule_warmup_and_decay() -> None:
    lr0 = _cosine_lr(0, total_steps=100, base_lr=1e-4, warmup_steps=10)
    lr_peak = _cosine_lr(9, total_steps=100, base_lr=1e-4, warmup_steps=10)
    lr_end = _cosine_lr(100, total_steps=100, base_lr=1e-4, warmup_steps=10)
    assert lr0 < lr_peak
    assert abs(lr_peak - 1e-4) < 1e-9
    assert abs(lr_end - 1e-5) < 1e-9


def test_pull_from_gdrive_skips_heavy_weights_and_rebuilds_csv(tmp_path: Path) -> None:
    fake_drive = tmp_path / "gdrive"
    remote_run = fake_drive / "runs" / "20261216_W1_e3"
    remote_run.mkdir(parents=True)
    (remote_run / "scores.json").write_text(
        json.dumps(
            {
                "phase": "dev",
                "n_items": 1000,
                "metrics": {"BERTScore-F1": 0.8512, "BERTScore-P": 0.86, "BERTScore-R": 0.843, "BLEU": 28.5, "ROUGE-L": 0.48, "Coverage": 1.0},
                "f1_per_country": {"Qatar": 0.86, "Egypt": 0.84},
            }
        ),
        encoding="utf-8",
    )
    (remote_run / "run_manifest.json").write_text(
        json.dumps({"job_id": "W1-full-e3-native", "timestamp_utc": "2026-12-16T20:00:00Z"}),
        encoding="utf-8",
    )
    (remote_run / "adapter_model.safetensors").write_bytes(b"heavy-weights")

    local_runs = tmp_path / "local_runs"
    res = pull_from_gdrive(runs_root=local_runs, gdrive_dir=fake_drive, include_weights=False)
    assert res["ok"] is True
    assert (local_runs / "20261216_W1_e3" / "scores.json").exists()
    assert not (local_runs / "20261216_W1_e3" / "adapter_model.safetensors").exists()

    csv_path = rebuild_results_csv(local_runs)
    assert csv_path.exists()
    assert "0.8512" in csv_path.read_text(encoding="utf-8")

    # Also test LaTeX paper table generation from the pulled run
    main_tex = generate_main_results_tex(local_runs, tmp_path / "main_results.tex", min_items=1000)
    assert "W1-full-e3-native" in main_tex
    assert "0.8512" in main_tex

    country_tex = generate_country_breakdown_tex(local_runs / "20261216_W1_e3", tmp_path / "country.tex")
    assert "Qatar" in country_tex


def test_red_team_audit_passes_gates_1_2_4_on_clean_repo(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    # Provide a valid mock submission zip so Gate 3 can also be verified end-to-end
    from tools.package_submission import package_submission

    preds = tmp_path / "preds.jsonl"
    ids = tmp_path / "ids.jsonl"
    preds.write_text('{"id":"x1","answer":"Koshari"}\n', encoding="utf-8")
    ids.write_text('{"id":"x1","question":"What dish?"}\n', encoding="utf-8")
    package_submission(preds, tmp_path / "sub", ids_path=ids, lang="en")

    audit = audit_workspace(root, submission_zip=tmp_path / "sub" / "prediction.zip", split_ids=ids)
    assert audit["all_pass"] is True
    assert audit["passed_gates"] == 4

    md_out = tmp_path / "RED_TEAM_AUDIT_REPORT.md"
    write_audit_markdown(audit, md_out)
    assert "PASS 4/4 Gates" in md_out.read_text(encoding="utf-8")


def test_simpo_loss_prefers_chosen_over_rejected() -> None:
    import math
    from src.vlm_runner import compute_simpo_loss

    good = compute_simpo_loss(-0.4, -1.5, beta=2.0, gamma=0.5, sft_weight=0.2)
    bad = compute_simpo_loss(-1.5, -0.4, beta=2.0, gamma=0.5, sft_weight=0.2)
    assert math.isfinite(good) and math.isfinite(bad)
    assert good < bad


def test_mdpo_visual_preference_loss_and_image_corruption() -> None:
    import math
    import numpy as np
    from PIL import Image
    from src.vlm_runner import _corrupt_image_for_mdpo, compute_mdpo_total_loss

    arr = np.zeros((128, 160, 3), dtype=np.uint8)
    arr[::2, ::2] = 255
    img = Image.fromarray(arr, mode="RGB")
    corrupt = _corrupt_image_for_mdpo(img)
    assert corrupt.size == img.size
    assert corrupt.mode == "RGB"
    assert np.std(np.asarray(corrupt)) < np.std(arr)

    vis_good = compute_mdpo_total_loss(-0.4, -1.5, corrupt_chosen_avg_logp=-1.4, mdpo_visual_weight=0.5)
    vis_bad = compute_mdpo_total_loss(-0.4, -1.5, corrupt_chosen_avg_logp=-0.2, mdpo_visual_weight=0.5)
    assert math.isfinite(vis_good) and math.isfinite(vis_bad)
    assert vis_good < vis_bad


def test_generate_batch_signature_matches_simpo_call():
    import inspect
    from src import vlm_runner

    sig = inspect.signature(vlm_runner._generate_batch)
    params = list(sig.parameters.keys())
    assert params == [
        "model",
        "processor",
        "items",
        "system_prompt",
        "max_new_tokens",
        "do_sample",
        "temperature",
        "top_p",
    ]
    src_text = inspect.getsource(vlm_runner.run_train_simpo)
    assert "image_variant=" not in src_text
    assert 'r.get("BERTScore-F1"' in src_text


def test_grpo_loss_and_curriculum_selector():
    import math
    from src.vlm_runner import _select_curriculum_rows, compute_grpo_loss

    ref = [-1.0, -1.0, -1.0, -1.0]
    rew = [0.92, 0.85, 0.80, 0.72]
    # Assigning higher logp to high-reward rollout should yield lower GRPO loss
    good_lp = [-0.6, -0.9, -1.1, -1.5]
    bad_lp = [-1.5, -1.1, -0.9, -0.6]
    l_good = compute_grpo_loss(good_lp, ref, rew, kl_beta=0.04)
    l_bad = compute_grpo_loss(bad_lp, ref, rew, kl_beta=0.04)
    assert math.isfinite(l_good) and math.isfinite(l_bad)
    assert l_good < l_bad

    rows = [
        {"id": "1", "question": "What color is the car?"},
        {"id": "2", "question": "What is the title of the Arabic book shown?"},
        {"id": "3", "question": "What historical landmark is visible?"},
        {"id": "4", "question": "How many apples are on the table?"},
    ]
    sel = _select_curriculum_rows(rows, max_n=2, mode="ocr_and_cultural", seed=42)
    assert {r["id"] for r in sel} == {"2", "3"}
    bal = _select_curriculum_rows(rows, max_n=2, mode="balanced_ocr_cultural", seed=42)
    assert len(bal) == 2 and len({r["id"] for r in bal} & {"2", "3"}) == 1 and len({r["id"] for r in bal} & {"1", "4"}) == 1
