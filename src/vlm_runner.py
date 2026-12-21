"""Unified GPU VLM engine for Molab RTX Pro 6000 (96GB) / Colab / Kaggle.

Supports modes:
- `probe`: verify GPU, VRAM, BF16, disk space, and Drive/HF sync config.
- `eval_greedy`: greedy evaluation on dev (smoke or full), resume-safe per-item checkpointing.
- `sample_candidates`: generate K diverse candidates (greedy + stochastic sampling + optional TTA) for mmBERT-MBR.
- `train_lora`: LoRA/rsLoRA fine-tuning on qa_mena_en train with dev loss evaluation and adapter export.
- `submit_devtest` / `submit_test`: run inference on devtest/test and run official format checker.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.assets import (
    format_user_prompt,
    load_hf_assets,
    resolve_adapter_spec,
    resolve_prompt,
    verify_sha256,
)
from src.merging import merge_peft_adapters_on_disk
from src.parsing import ParseResult, parse_response, summarize_parsing
from src.retrieval import GatedCulturalRetriever, format_gated_context
from src.review_html import build_review_html
from src.scoring import score_predictions

ROOT = Path(__file__).resolve().parents[1]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_hardware_probe(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    disk_tmp = shutil.disk_usage("/tmp" if Path("/tmp").exists() else str(out_dir))
    disk_cwd = shutil.disk_usage(str(out_dir))
    info: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "disk_tmp_free_gb": round(disk_tmp.free / (1024**3), 2),
        "disk_cwd_free_gb": round(disk_cwd.free / (1024**3), 2),
        "gdrive_sync_configured": bool(os.environ.get("GDRIVE_SYNC_DIR") or os.environ.get("RCLONE_REMOTE")),
        "hf_results_repo_configured": bool(os.environ.get("HF_RESULTS_REPO") and os.environ.get("HF_TOKEN")),
        "cuda_available": False,
        "gpus": [],
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)

    (out_dir / "probe.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


def ensure_split_data(split: str, media_root: Path) -> tuple[list[dict[str, Any]], Path]:
    """Download pinned QCRI/MMCQA-SemEval27 parquet rows and extract images for `split`."""
    assets = load_hf_assets()
    ds = assets["dataset"]
    split_cfg = ds["splits"][split]

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = Path(
        hf_hub_download(
            repo_id=ds["repo_id"],
            filename=split_cfg["rows_file"],
            repo_type="dataset",
            revision=ds["revision"],
        )
    )
    rows = pq.read_table(parquet_path).to_pylist()

    images_dir = media_root / "images"
    marker = media_root / f".extracted_{split}_{ds['revision'][:12]}"
    if not marker.exists():
        media_root.mkdir(parents=True, exist_ok=True)
        zip_path = Path(
            hf_hub_download(
                repo_id=ds["repo_id"],
                filename=split_cfg["images_zip"],
                repo_type="dataset",
                revision=ds["revision"],
            )
        )
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(media_root)
        marker.write_text(utc_now_iso(), encoding="utf-8")

    return rows, images_dir.parent


def _apply_fp32_vision_guard(model: Any) -> list[str]:
    """Keep vision encoder + patch merger in FP32 outside autocast (prevents Qwen2.5-VL FP16 '!!!!' bug)."""
    import torch

    upgraded: list[str] = []
    # Handle both plain model and PeftModel wrapper
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for attr in ("visual", "vision_tower", "multi_modal_projector"):
        mod = getattr(base, attr, None)
        if mod is None and hasattr(base, "model"):
            mod = getattr(base.model, attr, None)
        if mod is not None:
            mod.to(dtype=torch.float32)
            orig_forward = mod.forward

            def _make_fp32_forward(fn):
                def _wrapped(*args, **kwargs):
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        fp32_args = [
                            a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a
                            for a in args
                        ]
                        fp32_kwargs = {
                            k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                            for k, v in kwargs.items()
                        }
                        out = fn(*fp32_args, **fp32_kwargs)
                        if isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
                            raise RuntimeError(f"Non-finite values detected in vision module {attr}")
                        return out

                return _wrapped

            mod.forward = _make_fp32_forward(orig_forward)
            upgraded.append(attr)
    return upgraded


def resolve_job_artifact(
    job_id: str,
    rel_candidates: list[str],
    runs_root: Path | None = None,
) -> Path:
    """Resolve a file or directory produced by a prior job (locally in `runs/`, else from HF_RESULTS_REPO)."""
    base = runs_root or (ROOT / "runs")
    suffix = f"_{job_id}"

    def _find_local(search_root: Path) -> Path | None:
        if not search_root.exists():
            return None
        matching_dirs = sorted(
            (p for p in search_root.iterdir() if p.is_dir() and (p.name == job_id or p.name.endswith(suffix))),
            key=lambda p: p.name,
            reverse=True,
        )
        for run_dir in matching_dirs:
            for rel in rel_candidates:
                cand = run_dir / rel
                if cand.exists():
                    return cand
        return None

    local_hit = _find_local(base)
    if local_hit is not None:
        return local_hit

    repo_id = os.environ.get("HF_RESULTS_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip() or None
    if repo_id:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        run_names = sorted(
            {
                parts[1]
                for f in files
                if len(parts := f.split("/")) >= 3
                and parts[0] == "runs"
                and (parts[1] == job_id or parts[1].endswith(suffix))
            },
            reverse=True,
        )
        for run_name in run_names:
            for rel in rel_candidates:
                prefix = f"runs/{run_name}/{rel}"
                has_match = any(f == prefix or f.startswith(prefix + "/") for f in files)
                if has_match:
                    snap_dir = Path(
                        snapshot_download(
                            repo_id=repo_id,
                            repo_type="dataset",
                            token=token,
                            allow_patterns=[prefix, f"{prefix}/**"],
                        )
                    )
                    hit = snap_dir / "runs" / run_name / rel
                    if hit.exists():
                        return hit

    raise FileNotFoundError(
        f"Could not resolve any of {rel_candidates} for job {job_id!r} under {base} (or HF_RESULTS_REPO={repo_id or 'unset'})."
    )


def load_vlm_and_processor(cfg: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """Load base VLM + optional pinned PEFT adapter (never stacks E1 + E3)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assets = load_hf_assets()
    adapter_key = cfg.get("ADAPTER_KEY")
    adapter_spec = resolve_adapter_spec(adapter_key, assets) if adapter_key else None

    if adapter_spec is not None:
        base_key = adapter_spec["base_model_key"]
        base_cfg = assets["base_models"][base_key]
        model_repo = cfg.get("MODEL_NAME") or base_cfg["repo_id"]
        model_rev = cfg.get("MODEL_REVISION") or base_cfg.get("revision")
        precision_mode = cfg.get("PRECISION_MODE") or adapter_spec["precision_mode"]
    else:
        base_key = cfg.get("BASE_MODEL_KEY", "qwen25_vl_7b")
        base_cfg = assets["base_models"].get(base_key, {})
        model_repo = cfg.get("MODEL_NAME") or base_cfg.get("repo_id")
        model_rev = cfg.get("MODEL_REVISION") or base_cfg.get("revision")
        precision_mode = cfg.get("PRECISION_MODE") or base_cfg.get("default_precision", "bf16")

    if not model_repo:
        raise ValueError("Must provide MODEL_NAME, BASE_MODEL_KEY, or ADAPTER_KEY.")

    dtype = torch.bfloat16 if precision_mode == "bf16" else torch.float16
    max_pixels = int(
        cfg.get("MAX_PIXELS")
        or (adapter_spec["native_max_pixels"] if adapter_spec else 401408)
    )
    min_pixels = int(cfg.get("MIN_PIXELS", 256 * 28 * 28))

    try:
        processor = AutoProcessor.from_pretrained(
            model_repo,
            revision=model_rev,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev)
    model = AutoModelForImageTextToText.from_pretrained(
        model_repo,
        revision=model_rev,
        torch_dtype=dtype,
        attn_implementation=cfg.get("ATTN_IMPL", "sdpa"),
        device_map="auto",
    )

    provenance: dict[str, Any] = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "precision_mode": precision_mode,
        "torch_dtype": str(dtype),
        "max_pixels": max_pixels,
        "min_pixels": min_pixels,
        "adapter": None,
    }

    adapter_local_path = cfg.get("ADAPTER_LOCAL_PATH")
    adapter_from_job = cfg.get("ADAPTER_FROM_JOB")
    if adapter_spec is not None or adapter_local_path or adapter_from_job:
        from huggingface_hub import snapshot_download
        from peft import PeftModel

        if adapter_local_path:
            adapter_dir = Path(adapter_local_path)
            sha_check = None
        elif adapter_from_job:
            subdir = str(cfg.get("ADAPTER_SUBDIR") or "").strip()
            rel_cands = [subdir] if subdir else ["best_adapter", "merged_adapter", "adapter"]
            adapter_dir = resolve_job_artifact(str(adapter_from_job), rel_cands)
            sha_check = None
        else:
            assert adapter_spec is not None
            adapter_dir = Path(
                snapshot_download(
                    repo_id=adapter_spec["repo_id"],
                    revision=adapter_spec["revision"],
                )
            )
            weights_file = adapter_dir / "adapter_model.safetensors"
            sha_check = (
                verify_sha256(weights_file, adapter_spec.get("weights_sha256"))
                if weights_file.exists()
                else None
            )

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        provenance["adapter"] = {
            "key": adapter_key,
            "from_job": adapter_from_job,
            "local_dir": str(adapter_dir),
            "repo_id": adapter_spec["repo_id"] if adapter_spec else None,
            "branch": adapter_spec["branch"] if adapter_spec else None,
            "revision": adapter_spec["revision"] if adapter_spec else None,
            "weights_check": sha_check,
        }

    if precision_mode == "fp16_fp32_vision":
        provenance["fp32_vision_modules"] = _apply_fp32_vision_guard(model)

    model.eval()
    return model, processor, provenance


def _load_image_variant(image_path: Path, variant: str = "orig"):
    from PIL import Image, ImageEnhance

    img = Image.open(image_path).convert("RGB")
    if variant == "orig":
        return img
    if variant == "crop92":
        w, h = img.size
        dx, dy = int(w * 0.04), int(h * 0.04)
        return img.crop((dx, dy, w - dx, h - dy))
    if variant == "contrast115":
        return ImageEnhance.Contrast(img).enhance(1.15)
    return img


def _generate_one(
    model: Any,
    processor: Any,
    image_path: Path,
    system_prompt: str,
    user_text: str,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.9,
    image_variant: str = "orig",
) -> tuple[str, bool, int]:
    import torch

    img = _load_image_variant(image_path, variant=image_variant)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=[img], padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = int(inputs["input_ids"].shape[1])
    new_ids = output_ids[0][prompt_len:]
    n_new = int(new_ids.shape[0])
    hit_limit = n_new >= max_new_tokens
    raw_text = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
    return raw_text, hit_limit, n_new


def _generate_dual_view_single(
    model: Any,
    processor: Any,
    images: list[Any],
    system_prompt: str,
    user_text: str,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> tuple[str, bool, int]:
    """Single-item dual-view generation over [global_image, zoomed_evidence_crop] (V*-Zoom)."""
    import torch

    content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": user_text})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=images, padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = int(inputs["input_ids"].shape[1])
    new_ids = output_ids[0][prompt_len:]
    n_new = int(new_ids.shape[0])
    hit_limit = n_new >= max_new_tokens
    raw_text = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
    return raw_text, hit_limit, n_new


def _generate_batch(
    model: Any,
    processor: Any,
    items: list[tuple[Path, str, str]],
    system_prompt: str,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> list[tuple[str, bool, int]]:
    """Run left-padded batched VLM generation with automatic OOM half-splitting."""
    import torch

    if not items:
        return []
    if len(items) == 1:
        img_p, u_txt, var = items[0]
        return [
            _generate_one(
                model,
                processor,
                img_p,
                system_prompt,
                u_txt,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                image_variant=var,
            )
        ]

    tok = processor.tokenizer
    orig_padding_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        imgs = [_load_image_variant(img_p, variant=var) for img_p, _, var in items]
        prompts: list[str] = []
        for (_, u_txt, _), img in zip(items, imgs):
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": u_txt},
                    ],
                },
            ]
            prompts.append(
                processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )

        inputs = processor(text=prompts, images=imgs, padding=True, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)

        prompt_len = int(inputs["input_ids"].shape[1])
        results: list[tuple[str, bool, int]] = []
        pad_id = tok.pad_token_id
        for row_idx in range(len(items)):
            new_ids = output_ids[row_idx][prompt_len:]
            if pad_id is not None:
                non_pad = (new_ids != pad_id).nonzero(as_tuple=False)
                n_new = int(non_pad[-1].item() + 1) if len(non_pad) > 0 else 0
            else:
                n_new = int(new_ids.shape[0])
            hit_limit = n_new >= max_new_tokens
            raw_text = tok.decode(new_ids, skip_special_tokens=True)
            results.append((raw_text, hit_limit, n_new))
        return results
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        mid = len(items) // 2
        print(f"[vlm_runner] CUDA OOM at batch={len(items)}; splitting into {mid} + {len(items)-mid}", flush=True)
        return _generate_batch(
            model,
            processor,
            items[:mid],
            system_prompt,
            max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        ) + _generate_batch(
            model,
            processor,
            items[mid:],
            system_prompt,
            max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
    finally:
        tok.padding_side = orig_padding_side


def _select_rows(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    selected_ids = cfg.get("SELECTED_IDS") or []
    if selected_ids:
        wanted = {str(x) for x in selected_ids}
        return [r for r in rows if str(r["id"]) in wanted]
    run_mode = str(cfg.get("RUN_MODE", "smoke")).lower()
    if run_mode == "smoke":
        n_smoke = int(cfg.get("SMOKE_N", 5))
        return rows[:n_smoke]
    return rows


def run_eval_or_submit(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Execute `eval_greedy`, `sample_candidates`, `submit_devtest`, or `submit_test`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = str(cfg.get("MODE", "eval_greedy"))
    split = str(cfg.get("SPLIT", "devtest" if mode == "submit_devtest" else "dev"))
    media_root = Path(os.environ.get("MMCQA_MEDIA_ROOT", "/tmp/mmcqa_media"))

    rows_all, data_root = ensure_split_data(split, media_root)
    rows = _select_rows(rows_all, cfg)

    adapter_key = cfg.get("ADAPTER_KEY")
    assets = load_hf_assets()
    adapter_spec = resolve_adapter_spec(adapter_key, assets) if adapter_key else None
    prompt_key = cfg.get("PROMPT_KEY") or (adapter_spec["prompt_key"] if adapter_spec else "VLM_CONCISE")
    prompt_spec = resolve_prompt(prompt_key)
    parser_mode = str(cfg.get("PARSER_MODE") or prompt_spec.get("parser", "plain"))
    max_new_tokens = int(
        cfg.get("MAX_NEW_TOKENS")
        or (adapter_spec["native_max_new_tokens"] if adapter_spec else 128)
    )

    (out_dir / "prompt.json").write_text(
        json.dumps(prompt_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Load existing checkpoint for resume
    ckpt_path = out_dir / "raw_predictions.jsonl"
    done_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_by_id[str(obj["id"])] = obj

    # Optional W10 Visual-to-Wikipedia MENA Landmark RAG (precomputed BEFORE loading main VLM -> 0 extra VRAM)
    visual_rag_contexts: dict[str, str] = {}
    visual_rag_summary: dict[str, Any] | None = None
    if bool(cfg.get("VISUAL_WIKI_RAG", False)):
        from src.visual_rag import precompute_visual_rag_contexts

        visual_rag_contexts, visual_rag_summary = precompute_visual_rag_contexts(
            rows=rows,
            data_root=data_root,
            cache_dir=media_root / "wiki_siglip_cache",
            model_id=str(cfg.get("VISUAL_RAG_MODEL", "google/siglip-so400m-patch14-384")),
            min_cosine=float(cfg.get("VISUAL_RAG_MIN_COSINE", 0.85)),
            min_margin=float(cfg.get("VISUAL_RAG_MIN_MARGIN", 0.02)),
            require_landmark_question=bool(cfg.get("VISUAL_RAG_REQUIRE_LANDMARK_Q", True)),
        )

    model, processor, provenance = load_vlm_and_processor(cfg)

    t0 = time.time()
    is_sampling = mode == "sample_candidates"
    num_samples = int(cfg.get("NUM_SAMPLES", 5)) if is_sampling else 1
    sample_temp = float(cfg.get("SAMPLE_TEMPERATURE", 0.6))
    sample_top_p = float(cfg.get("SAMPLE_TOP_P", 0.9))
    tta_variants = list(cfg.get("TTA_VARIANTS") or ["orig"])

    retriever: GatedCulturalRetriever | None = None
    rag_file = cfg.get("RAG_PASSAGES_FILE")
    rag_min_score = float(cfg.get("RAG_MIN_SCORE", 6.0))
    rag_top_k = int(cfg.get("RAG_TOP_K", 1))
    if rag_file:
        rag_path = Path(rag_file)
        if not rag_path.is_absolute():
            rag_path = ROOT / rag_path
        if rag_path.exists():
            retriever = GatedCulturalRetriever.from_jsonl(rag_path)
    elif bool(cfg.get("RAG_FROM_TRAIN", False)):
        train_rows_rag, _ = ensure_split_data("train", media_root)
        passages = [
            {
                "id": str(tr["id"]),
                "title": str(tr.get("question", "")).strip(),
                "text": str(tr.get("answer", "")).strip(),
                "country": str(tr.get("country", "") or ""),
            }
            for tr in train_rows_rag
            if str(tr.get("answer") or "").strip()
        ]
        retriever = GatedCulturalRetriever(passages)
        print(f"[rag] Built zero-leakage GatedCulturalRetriever over {len(passages)} train items (min_score={rag_min_score}).", flush=True)
    rag_triggered = 0

    eval_batch_size = max(1, int(cfg.get("EVAL_BATCH_SIZE", 16)))
    pending_rows = [r for r in rows if str(r["id"]) not in done_by_id]

    use_gated_ocr = bool(cfg.get("GATED_SELF_OCR", False))
    ocr_max_pixels = int(cfg.get("OCR_MAX_PIXELS", 786432))
    ocr_max_new = int(cfg.get("OCR_MAX_NEW_TOKENS", 96))
    ocr_triggered_count = 0
    ocr_injected_count = 0
    ocr_samples_log: list[dict[str, Any]] = []
    if use_gated_ocr:
        from src.visual_rag import OCR_EXTRACTION_PROMPT, clean_ocr_text, should_trigger_ocr

    use_active_zoom = bool(cfg.get("ACTIVE_VISUAL_ZOOM", False))
    zoom_max_pixels_per_view = int(cfg.get("ZOOM_MAX_PIXELS_PER_VIEW", 524288))
    zoom_pad_ratio = float(cfg.get("ZOOM_PAD_RATIO", 0.12))
    zoom_triggered_count = 0
    zoom_applied_count = 0
    zoom_samples_log: list[dict[str, Any]] = []
    if use_active_zoom:
        from src.visual_zoom import (
            ZOOM_GROUNDING_SYSTEM_PROMPT,
            build_dual_view_user_prompt,
            build_zoom_grounding_prompt,
            crop_evidence_region,
            parse_normalized_bbox,
            should_trigger_visual_zoom,
        )

    sync_partial = bool(cfg.get("SYNC_PARTIAL", True)) and str(cfg.get("RUN_MODE", "full")).lower() != "smoke"
    sync_every_items = max(1, int(cfg.get("SYNC_EVERY_ITEMS", 200)))
    sync_every_seconds = float(cfg.get("SYNC_EVERY_SECONDS", 600.0))
    last_sync_ts = time.time()
    last_sync_count = len(done_by_id)

    def _sync_eval_progress(tag: str) -> None:
        try:
            from src.sync_io import sync_all

            rep = sync_all(out_dir, run_name=out_dir.name)
            print(f"[{mode}] Partial sync ({tag}): {rep}", flush=True)
        except Exception as exc:
            print(f"[{mode}] Partial sync ({tag}) warning: {exc}", flush=True)

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
        for b_start in range(0, len(pending_rows), eval_batch_size):
            chunk = pending_rows[b_start : b_start + eval_batch_size]
            t_batch = time.time()

            # Optional W8b Gated High-Res Arabic/French Self-OCR pass (same single VLM checkpoint)
            ocr_by_rid: dict[str, str] = {}
            if use_gated_ocr:
                ocr_indices: list[int] = []
                ocr_inputs: list[tuple[Path, str, str]] = []
                for c_i, row in enumerate(chunk):
                    if should_trigger_ocr(str(row["question"])):
                        ocr_triggered_count += 1
                        ocr_indices.append(c_i)
                        ocr_inputs.append((data_root / str(row["image"]), OCR_EXTRACTION_PROMPT, "orig"))
                if ocr_inputs:
                    img_proc = getattr(processor, "image_processor", None)
                    orig_mp = getattr(img_proc, "max_pixels", None) if img_proc is not None else None
                    try:
                        if img_proc is not None and orig_mp is not None and ocr_max_pixels > orig_mp:
                            img_proc.max_pixels = ocr_max_pixels
                        ocr_outs = _generate_batch(
                            model,
                            processor,
                            ocr_inputs,
                            "You are a precise multilingual OCR assistant.",
                            max_new_tokens=ocr_max_new,
                            do_sample=False,
                        )
                    finally:
                        if img_proc is not None and orig_mp is not None:
                            img_proc.max_pixels = orig_mp
                    for c_i, (raw_ocr, _, _) in zip(ocr_indices, ocr_outs):
                        cleaned_ocr = clean_ocr_text(raw_ocr)
                        if cleaned_ocr:
                            rid_ocr = str(chunk[c_i]["id"])
                            ocr_by_rid[rid_ocr] = cleaned_ocr
                            ocr_injected_count += 1
                            if len(ocr_samples_log) < 20:
                                ocr_samples_log.append({"id": rid_ocr, "ocr": cleaned_ocr})

            greedy_inputs: list[tuple[Path, str, str]] = []
            chunk_meta: list[dict[str, Any]] = []
            for row in chunk:
                rid = str(row["id"])
                img_path = data_root / str(row["image"])
                question_str = str(row["question"])
                base_user_text = format_user_prompt(prompt_spec, question_str)
                rag_hits = (
                    retriever.retrieve(
                        question_str,
                        top_k=rag_top_k,
                        min_word_bm25=rag_min_score,
                        prefer_country=str(row.get("country", "")) or None,
                    )
                    if retriever is not None
                    else []
                )
                if rag_hits:
                    rag_triggered += 1
                rag_prefix = format_gated_context(rag_hits)
                prefix_parts: list[str] = []
                if rag_hits and not is_sampling:
                    prefix_parts.append(rag_prefix.rstrip("\n"))
                if rid in visual_rag_contexts:
                    prefix_parts.append(visual_rag_contexts[rid])
                if rid in ocr_by_rid:
                    prefix_parts.append(f"[Visible text in image: {ocr_by_rid[rid]}]")
                user_text = ("\n".join(prefix_parts) + "\n" + base_user_text) if prefix_parts else base_user_text
                greedy_inputs.append((img_path, user_text, "orig"))
                chunk_meta.append(
                    {
                        "rid": rid,
                        "img_path": img_path,
                        "base_user_text": base_user_text,
                        "rag_hits": rag_hits,
                        "rag_prefix": rag_prefix,
                    }
                )

            # Optional V*-Zoom Active Visual Search & Dual-View Evidence Zoom (1 single VLM)
            zoom_bbox_by_rid: dict[str, tuple[int, int, int, int]] = {}
            if use_active_zoom:
                zoom_indices: list[int] = []
                zoom_ground_inputs: list[tuple[Path, str, str]] = []
                for c_i, row in enumerate(chunk):
                    q_str = str(row["question"])
                    if should_trigger_visual_zoom(q_str):
                        zoom_triggered_count += 1
                        zoom_indices.append(c_i)
                        zoom_ground_inputs.append(
                            (data_root / str(row["image"]), build_zoom_grounding_prompt(q_str), "orig")
                        )
                if zoom_ground_inputs:
                    ground_outs = _generate_batch(
                        model,
                        processor,
                        zoom_ground_inputs,
                        ZOOM_GROUNDING_SYSTEM_PROMPT,
                        max_new_tokens=32,
                        do_sample=False,
                    )
                    for c_i, (raw_bbox, _, _) in zip(zoom_indices, ground_outs):
                        bbox = parse_normalized_bbox(raw_bbox)
                        if bbox is not None:
                            rid_z = str(chunk[c_i]["id"])
                            zoom_bbox_by_rid[rid_z] = bbox
                            zoom_applied_count += 1
                            if len(zoom_samples_log) < 20:
                                zoom_samples_log.append({"id": rid_z, "bbox": list(bbox), "raw": raw_bbox[:60]})

            greedy_outs = _generate_batch(
                model,
                processor,
                greedy_inputs,
                prompt_spec["system"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            if zoom_bbox_by_rid:
                img_proc = getattr(processor, "image_processor", None)
                orig_mp = getattr(img_proc, "max_pixels", None) if img_proc is not None else None
                try:
                    if img_proc is not None and orig_mp is not None and zoom_max_pixels_per_view < orig_mp:
                        img_proc.max_pixels = zoom_max_pixels_per_view
                    for c_i, meta in enumerate(chunk_meta):
                        rid_z = meta["rid"]
                        if rid_z not in zoom_bbox_by_rid:
                            continue
                        full_img = _load_image_variant(meta["img_path"], variant="orig")
                        crop_img = crop_evidence_region(full_img, zoom_bbox_by_rid[rid_z], pad_ratio=zoom_pad_ratio)
                        dual_prompt = build_dual_view_user_prompt(greedy_inputs[c_i][1])
                        greedy_outs[c_i] = _generate_dual_view_single(
                            model,
                            processor,
                            [full_img, crop_img],
                            prompt_spec["system"],
                            dual_prompt,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                        )
                finally:
                    if img_proc is not None and orig_mp is not None:
                        img_proc.max_pixels = orig_mp

            # Optional batched TTA + stochastic sampling when is_sampling=True
            extra_by_idx: list[list[tuple[str, str, bool]]] = [[] for _ in chunk]
            if is_sampling:
                for v in tta_variants:
                    if v == "orig":
                        continue
                    v_inputs = [(m["img_path"], m["base_user_text"], v) for m in chunk_meta]
                    v_outs = _generate_batch(
                        model,
                        processor,
                        v_inputs,
                        prompt_spec["system"],
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                    for c_i, (r_v, hl_v, _) in enumerate(v_outs):
                        extra_by_idx[c_i].append((f"greedy_{v}", r_v, hl_v))

                sample_temps_cfg = cfg.get("SAMPLE_TEMPERATURES")
                sample_temps = (
                    [float(t) for t in sample_temps_cfg]
                    if isinstance(sample_temps_cfg, list) and len(sample_temps_cfg) > 0
                    else [sample_temp] * max(0, num_samples - 1)
                )
                for s_idx, cur_temp in enumerate(sample_temps):
                    v_s = tta_variants[s_idx % len(tta_variants)]
                    s_inputs = [(m["img_path"], m["base_user_text"], v_s) for m in chunk_meta]
                    s_outs = _generate_batch(
                        model,
                        processor,
                        s_inputs,
                        prompt_spec["system"],
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=cur_temp,
                        top_p=sample_top_p,
                    )
                    for c_i, (r_s, hl_s, _) in enumerate(s_outs):
                        extra_by_idx[c_i].append((f"sample{s_idx + 1}_t{cur_temp:.2f}_{v_s}", r_s, hl_s))

                diverse_sys_prompts = cfg.get("DIVERSE_SYSTEM_PROMPTS") or []
                for dp_idx, dp_sys in enumerate(diverse_sys_prompts):
                    dp_inputs = [(m["img_path"], m["base_user_text"], "orig") for m in chunk_meta]
                    dp_outs = _generate_batch(
                        model,
                        processor,
                        dp_inputs,
                        str(dp_sys),
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                    for c_i, (r_dp, hl_dp, _) in enumerate(dp_outs):
                        extra_by_idx[c_i].append((f"diverse_prompt_{dp_idx + 1}", r_dp, hl_dp))

                rag_indices = [c_i for c_i, m in enumerate(chunk_meta) if m["rag_hits"]]
                if rag_indices:
                    r_inputs = [
                        (chunk_meta[c_i]["img_path"], chunk_meta[c_i]["rag_prefix"] + chunk_meta[c_i]["base_user_text"], "orig")
                        for c_i in rag_indices
                    ]
                    r_outs = _generate_batch(
                        model,
                        processor,
                        r_inputs,
                        prompt_spec["system"],
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                    for c_i, (r_rag, hl_rag, _) in zip(rag_indices, r_outs):
                        extra_by_idx[c_i].append(("view4_gated_rag", r_rag, hl_rag))

            per_item_elapsed = round((time.time() - t_batch) / max(1, len(chunk)), 3)
            for c_i, meta in enumerate(chunk_meta):
                rid = meta["rid"]
                raw_greedy, hit_limit, n_tokens = greedy_outs[c_i]
                parsed = parse_response(raw_greedy, parser_mode=parser_mode, hit_token_limit=hit_limit)
                candidates = [parsed.answer]
                raw_candidates = [
                    {
                        "variant": "greedy_orig",
                        "raw": raw_greedy,
                        "answer": parsed.answer,
                        "parse_status": parsed.status,
                        "hit_token_limit": hit_limit,
                    }
                ]
                for var_name, r_ext, hl_ext in extra_by_idx[c_i]:
                    p_ext = parse_response(r_ext, parser_mode=parser_mode, hit_token_limit=hl_ext)
                    candidates.append(p_ext.answer)
                    raw_candidates.append(
                        {"variant": var_name, "raw": r_ext, "answer": p_ext.answer, "parse_status": p_ext.status}
                    )

                record = {
                    "id": rid,
                    "answer": parsed.answer,
                    "reasoning": parsed.reasoning,
                    "raw_output": raw_greedy,
                    "parse_status": parsed.status,
                    "hit_token_limit": hit_limit,
                    "n_new_tokens": n_tokens,
                    "elapsed_s": per_item_elapsed,
                    "candidates": candidates,
                    "raw_candidates": raw_candidates,
                }
                done_by_id[rid] = record
                ckpt_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt_fh.flush()
            try:
                os.fsync(ckpt_fh.fileno())
            except OSError:
                pass
            done_total = len(done_by_id)
            print(
                f"[{mode}] {done_total}/{len(rows)} (batch={len(chunk)}, {time.time() - t0:.1f}s) last_id={chunk_meta[-1]['rid']}",
                flush=True,
            )
            if sync_partial and done_total < len(rows) and (
                (done_total - last_sync_count) >= sync_every_items
                or (sync_every_seconds > 0 and (time.time() - last_sync_ts) >= sync_every_seconds)
            ):
                _sync_eval_progress(f"items_{done_total}")
                last_sync_ts = time.time()
                last_sync_count = done_total

    ordered = [done_by_id[str(r["id"])] for r in rows]
    pred_rows = [{"id": r["id"], "answer": r["answer"]} for r in ordered]
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8"
    )
    if is_sampling:
        cand_rows = [{"id": r["id"], "candidates": r["candidates"]} for r in ordered]
        (out_dir / "candidates.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in cand_rows) + "\n", encoding="utf-8"
        )

    parse_summary = summarize_parsing(
        [
            ParseResult(
                answer=r["answer"],
                reasoning=r.get("reasoning", ""),
                status=r.get("parse_status", "unknown"),
                hit_token_limit=bool(r.get("hit_token_limit", False)),
            )
            for r in ordered
        ]
    )
    (out_dir / "parsing_summary.json").write_text(
        json.dumps(parse_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    scores_result: dict[str, Any] | None = None
    has_gold = bool(rows) and all(str(r.get("answer") or "").strip() for r in rows)
    if has_gold and bool(cfg.get("RUN_SCORER", True)):
        scores_result = score_predictions(rows, pred_rows, out_dir=out_dir, lang="en", phase=split)
        build_review_html(
            run_id=out_dir.name,
            scores_payload=scores_result["scores"],
            per_sample=scores_result["per_sample"],
            raw_by_id=done_by_id,
            out_path=out_dir / "review.html",
        )

    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": mode,
        "split": split,
        "n_items": len(rows),
        "elapsed_s": round(time.time() - t0, 2),
        "config": cfg,
        "provenance": provenance,
        "parsing_summary": parse_summary,
        "metrics": scores_result["scores"]["metrics"] if scores_result else None,
        "visual_rag_summary": visual_rag_summary,
        "gated_ocr_summary": {
            "enabled": use_gated_ocr,
            "triggered_count": ocr_triggered_count,
            "injected_count": ocr_injected_count,
            "sample_extractions": ocr_samples_log,
        }
        if use_gated_ocr
        else None,
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "bundle_status.json").write_text(
        json.dumps({"status": "completed", "scored": scores_result is not None}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _attach_neftune_hook(model: Any, alpha: float):
    """Attach NEFTune uniform noise to input embeddings during training (matching TaskQA)."""
    import torch

    if alpha <= 0.0:
        return None
    emb_layer = model.get_input_embeddings()
    if emb_layer is None:
        return None

    def _hook(_module, _inp, output):
        if not _module.training or not isinstance(output, torch.Tensor):
            return output
        dims = float(output.shape[1] * output.shape[2]) if output.ndim >= 3 else float(output.numel())
        mag = alpha / math.sqrt(max(dims, 1.0))
        noise = torch.empty_like(output).uniform_(-mag, mag)
        return output + noise

    return emb_layer.register_forward_hook(_hook)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _eval_dev_loss(
    model: Any,
    processor: Any,
    dev_rows: list[dict[str, Any]],
    data_root: Path,
    prompt_spec: dict[str, Any],
    device: Any,
) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for row in dev_rows:
            img = _load_image_variant(data_root / str(row["image"]))
            user_text = format_user_prompt(prompt_spec, str(row["question"]))
            answer = str(row["answer"]).strip()
            messages = [
                {"role": "system", "content": [{"type": "text", "text": prompt_spec["system"]}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user_text}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            prompt_only = processor.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            full_inputs = processor(text=[full_text], images=[img], return_tensors="pt")
            prompt_inputs = processor(text=[prompt_only], images=[img], return_tensors="pt")

            labels = full_inputs["input_ids"].clone()
            labels[:, : int(prompt_inputs["input_ids"].shape[1])] = -100
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in full_inputs.items()}
            batch["labels"] = labels.to(device)
            out = model(**batch)
            if torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def _save_trainer_state(ckpt_dir: Path, state: dict[str, Any]) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "trainer_state.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _load_trainer_state(ckpt_dir: Path) -> dict[str, Any] | None:
    path = ckpt_dir / "trainer_state.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _select_curriculum_rows(
    rows: list[dict[str, Any]],
    max_n: int | None,
    mode: str = "none",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select a train-only curriculum subset prioritizing OCR/cultural-entity questions."""
    import random as _random

    if not max_n or max_n >= len(rows):
        return list(rows)
    rng = _random.Random(seed)
    if str(mode).lower() not in {"ocr_and_cultural", "balanced_ocr_cultural"}:
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        return [rows[i] for i in idxs[:max_n]]

    keywords = (
        "title", "sign", "text", "written", "banner", "book", "label", "logo", "arabic", "french",
        "landmark", "fort", "fortress", "mosque", "monument", "ruins", "historical", "significance",
        "traditional", "cultural", "heritage", "festival", "dance", "attire", "garment", "city",
    )
    priority: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for r in rows:
        q = str(r.get("question", "")).lower()
        if any(k in q for k in keywords):
            priority.append(r)
        else:
            rest.append(r)
    rng.shuffle(priority)
    rng.shuffle(rest)
    if str(mode).lower() == "balanced_ocr_cultural":
        half = max_n // 2
        sel_p = priority[:half]
        sel_r = rest[: max_n - len(sel_p)]
        selected = sel_p + sel_r
        if len(selected) < max_n:
            selected.extend(priority[len(sel_p) : len(sel_p) + (max_n - len(selected))])
        rng.shuffle(selected)
        return selected[:max_n]
    selected = priority[:max_n]
    if len(selected) < max_n:
        selected.extend(rest[: max_n - len(selected)])
    return selected


def run_train_lora(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Fine-tune an open-weight VLM with rsLoRA + NEFTune + cosine LR + crash-resilient checkpoints."""
    import random
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("SEED", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    media_root = Path(os.environ.get("MMCQA_MEDIA_ROOT", "/tmp/mmcqa_media"))
    train_rows, data_root = ensure_split_data("train", media_root)
    dev_rows, _ = ensure_split_data("dev", media_root)

    run_mode = str(cfg.get("RUN_MODE", "smoke")).lower()
    if run_mode == "smoke":
        train_rows = train_rows[: int(cfg.get("SMOKE_TRAIN_N", 16))]
        dev_rows = dev_rows[: int(cfg.get("SMOKE_N", 5))]
    else:
        subset_n = int(cfg.get("TRAIN_SUBSET_N", 0)) or None
        curriculum_mode = str(cfg.get("CURRICULUM_MODE", "none"))
        train_rows = _select_curriculum_rows(train_rows, subset_n, mode=curriculum_mode, seed=seed)
        dev_eval_n = int(cfg.get("DEV_LOSS_EVAL_N", 200))
        dev_rows = dev_rows[:dev_eval_n]

    assets = load_hf_assets()
    base_key = cfg.get("BASE_MODEL_KEY", "qwen25_vl_7b")
    base_cfg = assets["base_models"].get(base_key, {})
    model_repo = cfg.get("MODEL_NAME") or base_cfg["repo_id"]
    model_rev = cfg.get("MODEL_REVISION") or base_cfg.get("revision")
    precision_mode = cfg.get("PRECISION_MODE", "bf16")
    dtype = torch.bfloat16 if precision_mode == "bf16" else torch.float16
    max_pixels = int(cfg.get("MAX_PIXELS", 401408))
    prompt_spec = resolve_prompt(cfg.get("PROMPT_KEY", "E1"))

    try:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev, max_pixels=max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev)
    model = AutoModelForImageTextToText.from_pretrained(
        model_repo,
        revision=model_rev,
        torch_dtype=dtype,
        attn_implementation=cfg.get("ATTN_IMPL", "sdpa"),
        device_map="auto",
    )
    if precision_mode == "fp16_fp32_vision":
        _apply_fp32_vision_guard(model)

    ckpt_latest_dir = out_dir / "checkpoint_latest"
    resume_ckpt_dir: Path | None = None
    if cfg.get("RESUME_CHECKPOINT_DIR"):
        cand = Path(str(cfg["RESUME_CHECKPOINT_DIR"]))
        if (cand / "trainer_state.json").exists():
            resume_ckpt_dir = cand
    elif (ckpt_latest_dir / "trainer_state.json").exists():
        resume_ckpt_dir = ckpt_latest_dir

    if resume_ckpt_dir is not None and (resume_ckpt_dir / "adapter").exists():
        print(f"[train_lora] Resuming trainable PEFT adapter from {resume_ckpt_dir / 'adapter'}", flush=True)
        model = PeftModel.from_pretrained(model, str(resume_ckpt_dir / "adapter"), is_trainable=True)
    elif cfg.get("INIT_ADAPTER_FROM_JOB"):
        init_job = str(cfg["INIT_ADAPTER_FROM_JOB"])
        subdir = str(cfg.get("ADAPTER_SUBDIR") or "").strip()
        rel_cands = [subdir] if subdir else ["best_adapter", "merged_adapter", "adapter"]
        init_dir = resolve_job_artifact(init_job, rel_cands)
        print(f"[train_lora] Continuing trainable PEFT adapter from {init_dir}", flush=True)
        model = PeftModel.from_pretrained(model, str(init_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=int(cfg.get("LORA_R", 32)),
            lora_alpha=int(cfg.get("LORA_ALPHA", 64)),
            lora_dropout=float(cfg.get("LORA_DROPOUT", 0.05)),
            use_rslora=bool(cfg.get("USE_RSLORA", True)),
            target_modules=list(
                cfg.get("LORA_TARGETS")
                or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            ),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    if bool(cfg.get("GRAD_CHECKPOINTING", True)):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    neft_alpha = float(cfg.get("NEFT_ALPHA", 5.0))
    neft_handle = _attach_neftune_hook(model, neft_alpha)

    base_lr = float(cfg.get("LEARNING_RATE", 1e-4))
    epochs = int(cfg.get("NUM_EPOCHS", 1))
    train_bs = max(1, int(cfg.get("TRAIN_BATCH_SIZE", 4)))
    grad_accum = max(1, int(cfg.get("GRAD_ACCUM", 16)))
    total_steps = max(1, math.ceil(len(train_rows) / grad_accum) * epochs)
    warmup_steps = int(round(total_steps * float(cfg.get("WARMUP_RATIO", 0.05))))
    eval_every = int(cfg.get("EVAL_EVERY_STEPS", max(1, total_steps // 4)))
    ckpt_every = int(cfg.get("SAVE_CHECKPOINT_EVERY_STEPS", eval_every))
    ckpt_every_seconds = float(cfg.get("SAVE_CHECKPOINT_EVERY_SECONDS", 900.0))
    sync_on_best = bool(cfg.get("SYNC_ON_BEST", True))
    sync_on_ckpt = bool(cfg.get("SYNC_ON_CHECKPOINT", True))
    last_ckpt_ts = time.time()

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

    def _backward_microbatch(mb_rows: list[dict[str, Any]], accum_divisor: int) -> list[float]:
        if not mb_rows:
            return []
        tok = processor.tokenizer
        orig_pad_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "right"
        try:
            imgs = [_load_image_variant(data_root / str(r["image"])) for r in mb_rows]
            full_texts: list[str] = []
            prompt_lens: list[int] = []
            for r, img in zip(mb_rows, imgs):
                u_txt = format_user_prompt(prompt_spec, str(r["question"]))
                ans = str(r["answer"]).strip()
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": prompt_spec["system"]}]},
                    {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": u_txt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                ]
                p_only = processor.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
                f_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                p_in = processor(text=[p_only], images=[img], return_tensors="pt")
                prompt_lens.append(int(p_in["input_ids"].shape[1]))
                full_texts.append(f_txt)

            full_inputs = processor(text=full_texts, images=imgs, padding=True, return_tensors="pt")
            labels = full_inputs["input_ids"].clone()
            pad_id = tok.pad_token_id
            for b_i, p_len in enumerate(prompt_lens):
                labels[b_i, :p_len] = -100
            if pad_id is not None:
                labels[labels == pad_id] = -100

            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in full_inputs.items()}
            batch["labels"] = labels.to(device)
            out = model(**batch)
            loss_val = float(out.loss.item())
            scaled = out.loss * (float(len(mb_rows)) / float(accum_divisor))
            if not torch.isfinite(scaled):
                raise RuntimeError("Non-finite loss during batched training")
            scaled.backward()
            return [loss_val] * len(mb_rows)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(mb_rows) == 1:
                raise
            mid = len(mb_rows) // 2
            print(f"[train_lora] CUDA OOM at train_bs={len(mb_rows)}; splitting into {mid}+{len(mb_rows)-mid}", flush=True)
            return _backward_microbatch(mb_rows[:mid], accum_divisor) + _backward_microbatch(mb_rows[mid:], accum_divisor)
        finally:
            tok.padding_side = orig_pad_side

    t0 = time.time()
    model.train()
    device = next(model.parameters()).device
    losses: list[float] = []
    eval_history: list[dict[str, Any]] = []
    best_dev_loss = float("inf")
    best_step = 0
    best_adapter_dir = out_dir / "best_adapter"
    step = 0
    start_epoch = 0
    resume_mb_start = 0
    resume_order: list[int] | None = None

    if resume_ckpt_dir is not None:
        st = _load_trainer_state(resume_ckpt_dir)
        if st:
            step = int(st.get("step", 0))
            start_epoch = int(st.get("epoch", 0))
            resume_mb_start = int(st.get("next_mb_start", 0))
            best_step = int(st.get("best_step", 0))
            raw_best = st.get("best_dev_loss")
            best_dev_loss = float(raw_best) if raw_best is not None else float("inf")
            eval_history = list(st.get("eval_history") or [])
            resume_order = list(st.get("order")) if isinstance(st.get("order"), list) else None
            opt_path = resume_ckpt_dir / "optimizer.pt"
            if opt_path.exists():
                optimizer.load_state_dict(torch.load(str(opt_path), map_location="cpu"))
            print(
                f"[train_lora] Restored checkpoint: epoch={start_epoch} next_mb_start={resume_mb_start} step={step} best_dev_loss={best_dev_loss}",
                flush=True,
            )

    def _sync_progress(tag: str) -> None:
        try:
            from src.sync_io import sync_all

            rep = sync_all(out_dir, run_name=out_dir.name)
            print(f"[train_lora] synced ({tag}) at step={step}: {rep}", flush=True)
        except Exception as sync_exc:  # noqa: BLE001
            print(f"[train_lora] sync ({tag}) warning: {sync_exc}", flush=True)

    optimizer.zero_grad()

    try:
        for epoch in range(start_epoch, epochs):
            if epoch == start_epoch and resume_order is not None and len(resume_order) == len(train_rows):
                order = resume_order
                mb_begin = resume_mb_start
            else:
                order = list(range(len(train_rows)))
                random.shuffle(order)
                mb_begin = 0
            processed_in_accum = 0
            for mb_start in range(mb_begin, len(order), train_bs):
                mb_indices = order[mb_start : mb_start + train_bs]
                mb_rows = [train_rows[i] for i in mb_indices]
                mb_losses = _backward_microbatch(mb_rows, max(1, grad_accum))
                losses.extend(mb_losses)
                processed_in_accum += len(mb_rows)

                next_mb = mb_start + len(mb_rows)
                is_epoch_end = next_mb >= len(order)
                if processed_in_accum >= grad_accum or is_epoch_end:
                    cur_lr = _cosine_lr(step, total_steps, base_lr, warmup_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    processed_in_accum = 0
                    step += 1
                    if step % 10 == 0 or is_epoch_end:
                        avg_l = sum(losses[-grad_accum:]) / max(1, len(losses[-grad_accum:]))
                        print(
                            f"[train_lora] epoch={epoch+1} step={step}/{total_steps} bs={train_bs} lr={cur_lr:.2e} loss={avg_l:.4f}",
                            flush=True,
                        )
                    did_sync = False
                    if dev_rows and (step % eval_every == 0 or step == total_steps):
                        d_loss = _eval_dev_loss(model, processor, dev_rows, data_root, prompt_spec, device)
                        eval_history.append({"step": step, "dev_loss": round(d_loss, 6), "lr": cur_lr})
                        print(f"[train_lora] step={step} dev_loss={d_loss:.4f} (best={best_dev_loss:.4f})", flush=True)
                        if d_loss < best_dev_loss:
                            best_dev_loss = d_loss
                            best_step = step
                            model.save_pretrained(str(best_adapter_dir))
                            processor.save_pretrained(str(best_adapter_dir))
                            (out_dir / "training_log.json").write_text(
                                json.dumps(
                                    {"eval_history": eval_history, "best_step": best_step, "best_dev_loss": best_dev_loss},
                                    indent=2,
                                )
                                + "\n",
                                encoding="utf-8",
                            )
                            if sync_on_best:
                                _sync_progress("best_adapter")
                                did_sync = True
                    should_ckpt = (ckpt_every > 0 and (step % ckpt_every == 0 or is_epoch_end)) or (
                        ckpt_every_seconds > 0 and (time.time() - last_ckpt_ts) >= ckpt_every_seconds
                    )
                    if should_ckpt:
                        (ckpt_latest_dir / "adapter").mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(ckpt_latest_dir / "adapter"))
                        torch.save(optimizer.state_dict(), str(ckpt_latest_dir / "optimizer.pt"))
                        _save_trainer_state(
                            ckpt_latest_dir,
                            {
                                "epoch": epoch + 1 if is_epoch_end else epoch,
                                "next_mb_start": 0 if is_epoch_end else next_mb,
                                "step": step,
                                "best_step": best_step,
                                "best_dev_loss": best_dev_loss if math.isfinite(best_dev_loss) else None,
                                "eval_history": eval_history,
                                "seed": seed,
                                "order": [] if is_epoch_end else order,
                            },
                        )
                        last_ckpt_ts = time.time()
                        if sync_on_ckpt and not did_sync:
                            _sync_progress("checkpoint_latest")
    finally:
        if neft_handle is not None:
            neft_handle.remove()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    if not best_adapter_dir.exists():
        model.save_pretrained(str(best_adapter_dir))
        processor.save_pretrained(str(best_adapter_dir))

    (out_dir / "prompt.json").write_text(json.dumps(prompt_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "training_log.json").write_text(
        json.dumps({"eval_history": eval_history, "best_step": best_step, "best_dev_loss": best_dev_loss}, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": "train_lora",
        "model_repo": model_repo,
        "model_revision": model_rev,
        "precision_mode": precision_mode,
        "neft_alpha": neft_alpha,
        "seed": seed,
        "train_items": len(train_rows),
        "dev_eval_items": len(dev_rows),
        "optimizer_steps": step,
        "mean_train_loss": round(sum(losses) / max(1, len(losses)), 6),
        "best_step": best_step,
        "best_dev_loss": round(best_dev_loss, 6) if math.isfinite(best_dev_loss) else None,
        "elapsed_s": round(time.time() - t0, 2),
        "adapter_dir": str(adapter_dir),
        "best_adapter_dir": str(best_adapter_dir),
        "config": cfg,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_merge_adapters(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Merge multiple same-architecture PEFT adapters using Linear Soup, TIES, or Iso-C."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [Path(p) for p in (cfg.get("MERGE_ADAPTERS") or [])]
    for jid in (cfg.get("MERGE_FROM_JOBS") or []):
        subdir = str(cfg.get("ADAPTER_SUBDIR") or "").strip()
        rel_cands = [subdir] if subdir else ["best_adapter", "merged_adapter", "adapter"]
        sources.append(resolve_job_artifact(str(jid), rel_cands))
    if not sources:
        raise ValueError("merge_adapters requires MERGE_ADAPTERS or MERGE_FROM_JOBS.")
    method = str(cfg.get("MERGE_METHOD", "iso_c"))
    weights = cfg.get("MERGE_WEIGHTS")
    out_rank = cfg.get("MERGE_OUT_RANK")
    density = float(cfg.get("MERGE_DENSITY", 0.5))
    norm_preserve = bool(cfg.get("MERGE_NORM_PRESERVE", False))

    merged_dir = out_dir / "merged_adapter"
    report = merge_peft_adapters_on_disk(
        adapter_dirs=sources,
        out_dir=merged_dir,
        method=method,
        weights=weights,
        out_rank=out_rank,
        density=density,
        norm_preserve=norm_preserve,
    )
    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": "merge_adapters",
        "merged_adapter_dir": str(merged_dir),
        "merge_report": report,
        "config": cfg,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_eval_mbr(cfg: dict[str, Any], out_dir: Path, runs_root: Path | None = None) -> dict[str, Any]:
    """Run GPU mmBERT Layer-17 MBR over candidate pools produced by prior jobs."""
    from src.mbr import build_mmbert_pairwise_fn, select_mbr_batch
    from tools.eval_offline_mbr import load_candidate_pool

    out_dir.mkdir(parents=True, exist_ok=True)
    split = str(cfg.get("SPLIT", "dev"))
    cand_jobs = list(cfg.get("CANDIDATE_JOBS") or [])
    cand_paths_raw = list(cfg.get("CANDIDATE_PATHS") or [])
    weights = cfg.get("CANDIDATE_WEIGHTS")
    beta = float(cfg.get("MBR_BETA", 1.0))
    batch_size = int(cfg.get("MBR_BATCH_SIZE", 128))

    resolved_paths: list[Path] = []
    for jid in cand_jobs:
        resolved_paths.append(
            resolve_job_artifact(str(jid), ["candidates.jsonl", "predictions.jsonl"], runs_root=runs_root)
        )
    for p_str in cand_paths_raw:
        p = Path(p_str)
        if not p.is_absolute():
            p = ROOT / p
        resolved_paths.append(p)
    if not resolved_paths:
        raise ValueError("eval_mbr requires CANDIDATE_JOBS or CANDIDATE_PATHS.")

    t0 = time.time()
    items = load_candidate_pool(resolved_paths, source_weights=weights)
    pairwise_fn = build_mmbert_pairwise_fn(batch_size=batch_size)
    selected = select_mbr_batch(items, pairwise_fn=pairwise_fn, beta=beta)

    pred_rows = [{"id": r["id"], "answer": r["answer"]} for r in selected]
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "mbr_details.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8"
    )
    (out_dir / "prompt.json").write_text(
        json.dumps(
            {
                "mode": "eval_mbr",
                "candidate_jobs": cand_jobs,
                "candidate_sources": [str(p) for p in resolved_paths],
                "weights": weights or [1.0] * len(resolved_paths),
                "beta": beta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    scores_result: dict[str, Any] | None = None
    if bool(cfg.get("RUN_SCORER", True)) and split in {"dev", "train"}:
        media_root = Path(os.environ.get("MMCQA_MEDIA_ROOT", "/tmp/mmcqa_media"))
        rows_all, _ = ensure_split_data(split, media_root)
        wanted = {str(r["id"]) for r in pred_rows}
        gold_rows = [r for r in rows_all if str(r["id"]) in wanted]
        if gold_rows and all(str(r.get("answer") or "").strip() for r in gold_rows):
            scores_result = score_predictions(gold_rows, pred_rows, out_dir=out_dir, lang="en", phase=split)
            build_review_html(
                run_id=out_dir.name,
                scores_payload=scores_result["scores"],
                per_sample=scores_result["per_sample"],
                out_path=out_dir / "review.html",
            )

    summary = {
        "n_items": len(selected),
        "candidate_jobs": cand_jobs,
        "sources": [str(p) for p in resolved_paths],
        "weights": weights or [1.0] * len(resolved_paths),
        "beta": beta,
        "metrics": scores_result["scores"]["metrics"] if scores_result else None,
    }
    (out_dir / "mbr_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": "eval_mbr",
        "split": split,
        "n_items": len(selected),
        "elapsed_s": round(time.time() - t0, 2),
        "config": cfg,
        "mbr_summary": summary,
        "metrics": summary["metrics"],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "bundle_status.json").write_text(
        json.dumps({"status": "completed", "scored": scores_result is not None}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def compute_simpo_loss(
    chosen_avg_logp: Any,
    rejected_avg_logp: Any,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.2,
) -> Any:
    """Reference-free SimPO loss (Meng et al., 2024) + optional SFT NLL anchor."""
    logits = beta * (chosen_avg_logp - rejected_avg_logp) - gamma
    if isinstance(chosen_avg_logp, (int, float)) and isinstance(rejected_avg_logp, (int, float)):
        # Numerically stable -log(sigmoid(x)) = log(1 + exp(-x))
        simpo = math.log1p(math.exp(-logits)) if logits >= 0 else (-logits + math.log1p(math.exp(logits)))
        return simpo + sft_weight * (-chosen_avg_logp) if sft_weight > 0.0 else simpo
    import torch.nn.functional as F

    simpo = -F.logsigmoid(logits)
    if sft_weight > 0.0:
        return simpo + sft_weight * (-chosen_avg_logp)
    return simpo


def _corrupt_image_for_mdpo(img: Any) -> Any:
    """Create a resolution-corrupted image (25% downscale + Gaussian blur) for mDPO visual grounding preference."""
    from PIL import Image, ImageFilter

    rgb = img.convert("RGB")
    w, h = rgb.size
    small_w, small_h = max(32, w // 4), max(32, h // 4)
    corrupt = rgb.resize((small_w, small_h), Image.Resampling.BILINEAR)
    corrupt = corrupt.filter(ImageFilter.GaussianBlur(radius=3.0))
    return corrupt.resize((w, h), Image.Resampling.BILINEAR)


def compute_mdpo_total_loss(
    chosen_avg_logp: Any,
    rejected_avg_logp: Any,
    corrupt_chosen_avg_logp: Any = None,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.25,
    mdpo_visual_weight: float = 0.0,
) -> Any:
    """Combine SimPO text preference with optional mDPO conditional visual preference (Wang et al., 2024)."""
    text_loss = compute_simpo_loss(
        chosen_avg_logp,
        rejected_avg_logp,
        beta=beta,
        gamma=gamma,
        sft_weight=sft_weight,
    )
    if mdpo_visual_weight > 0.0 and corrupt_chosen_avg_logp is not None:
        vis_loss = compute_simpo_loss(
            chosen_avg_logp,
            corrupt_chosen_avg_logp,
            beta=beta,
            gamma=gamma,
            sft_weight=0.0,
        )
        return text_loss + mdpo_visual_weight * vis_loss
    return text_loss


def _seq_avg_logp(model: Any, processor: Any, img: Any, prompt_spec: dict[str, Any], question: str, answer: str, device: Any):
    """Compute differentiable length-normalized average log-probability of `answer` given `(img, question)`."""
    import torch
    import torch.nn.functional as F

    user_text = format_user_prompt(prompt_spec, question)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": prompt_spec["system"]}]},
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer.strip()}]},
    ]
    prompt_only = processor.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full_inputs = processor(text=[full_text], images=[img], return_tensors="pt")
    prompt_inputs = processor(text=[prompt_only], images=[img], return_tensors="pt")

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    input_ids = full_inputs["input_ids"].to(device)
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in full_inputs.items()}
    out = model(**batch)

    # Shift logits & labels by 1 for causal LM next-token log-prob (slice answer tokens before FP32 cast)
    start_idx = max(0, prompt_len - 1)
    if start_idx >= max(0, input_ids.shape[1] - 1):
        start_idx = 0
    ans_logits = out.logits[:, start_idx:-1, :].float()
    ans_labels = input_ids[:, start_idx + 1 :]

    log_probs = F.log_softmax(ans_logits, dim=-1)
    token_logp = log_probs.gather(-1, ans_labels.unsqueeze(-1)).squeeze(-1)
    return token_logp.mean()


def run_train_simpo(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Reference-free mmBERT-F1-aligned SimPO fine-tuning on `train` (zero dev leakage, zero test-time overhead)."""
    import gc
    import random
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("SEED", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    media_root = Path(os.environ.get("MMCQA_MEDIA_ROOT", "/tmp/mmcqa_media"))
    train_rows_all, data_root = ensure_split_data("train", media_root)
    dev_rows_all, _ = ensure_split_data("dev", media_root)

    run_mode = str(cfg.get("RUN_MODE", "smoke")).lower()
    if run_mode == "smoke":
        sample_n = int(cfg.get("SMOKE_TRAIN_N", 16))
        dev_rows = dev_rows_all[: int(cfg.get("SMOKE_N", 5))]
    else:
        sample_n = int(cfg.get("SIMPO_TRAIN_N", 1200))
        dev_rows = dev_rows_all[: int(cfg.get("DEV_LOSS_EVAL_N", 200))]

    rng = random.Random(seed)
    indices = list(range(len(train_rows_all)))
    rng.shuffle(indices)
    pool_rows = [train_rows_all[i] for i in indices[:sample_n]]

    assets = load_hf_assets()
    base_key = cfg.get("BASE_MODEL_KEY", "qwen3_vl_8b")
    base_cfg = assets["base_models"].get(base_key, {})
    model_repo = cfg.get("MODEL_NAME") or base_cfg["repo_id"]
    model_rev = cfg.get("MODEL_REVISION") or base_cfg.get("revision")
    precision_mode = cfg.get("PRECISION_MODE", "bf16")
    dtype = torch.bfloat16 if precision_mode == "bf16" else torch.float16
    max_pixels = int(cfg.get("MAX_PIXELS", 401408))
    prompt_spec = resolve_prompt(cfg.get("PROMPT_KEY", "E1"))
    parser_mode = str(cfg.get("PARSER_MODE") or prompt_spec.get("parser", "plain"))

    try:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev, max_pixels=max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev)

    model = AutoModelForImageTextToText.from_pretrained(
        model_repo,
        revision=model_rev,
        torch_dtype=dtype,
        attn_implementation=cfg.get("ATTN_IMPL", "sdpa"),
        device_map="auto",
    )

    init_job = cfg.get("ADAPTER_FROM_JOB")
    if not init_job:
        raise ValueError("train_simpo requires ADAPTER_FROM_JOB pointing to an SFT adapter.")
    subdir = str(cfg.get("ADAPTER_SUBDIR") or "").strip()
    rel_cands = [subdir] if subdir else ["best_adapter", "merged_adapter", "adapter"]
    init_adapter_dir = resolve_job_artifact(str(init_job), rel_cands)

    ckpt_latest_dir = out_dir / "checkpoint_latest"
    resume_ckpt_dir: Path | None = None
    if cfg.get("RESUME_CHECKPOINT_DIR"):
        cand_ckpt = Path(str(cfg["RESUME_CHECKPOINT_DIR"]))
        if cand_ckpt.exists():
            resume_ckpt_dir = cand_ckpt
    elif (ckpt_latest_dir / "adapter").exists():
        resume_ckpt_dir = ckpt_latest_dir

    if resume_ckpt_dir is not None and (resume_ckpt_dir / "adapter").exists():
        print(f"[train_simpo] Resuming trainable PEFT adapter from {resume_ckpt_dir / 'adapter'}", flush=True)
        model = PeftModel.from_pretrained(model, str(resume_ckpt_dir / "adapter"), is_trainable=True)
    else:
        model = PeftModel.from_pretrained(model, str(init_adapter_dir), is_trainable=True)

    sync_on_ckpt = bool(cfg.get("SYNC_ON_CHECKPOINT", True)) and run_mode != "smoke"

    def _sync_simpo_progress(tag: str) -> None:
        try:
            from src.sync_io import sync_all

            rep = sync_all(out_dir, run_name=out_dir.name)
            print(f"[train_simpo] Sync ({tag}): {rep}", flush=True)
        except Exception as exc:
            print(f"[train_simpo] Sync ({tag}) warning: {exc}", flush=True)

    # Phase 1: Generate on-policy stochastic negatives on `train` (resume-safe per batch)
    t0 = time.time()
    model.eval()
    eval_bs = max(1, int(cfg.get("EVAL_BATCH_SIZE", 24)))
    neg_temp = float(cfg.get("SIMPO_NEG_TEMPERATURE", 0.8))
    max_new = int(cfg.get("MAX_NEW_TOKENS", 128))
    neg_ckpt_path = out_dir / "neg_preds.jsonl"
    neg_done_by_id: dict[str, dict[str, Any]] = {}
    if neg_ckpt_path.exists():
        for line in neg_ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                neg_done_by_id[str(obj["id"])] = obj
    pending_pool = [r for r in pool_rows if str(r["id"]) not in neg_done_by_id]
    last_neg_sync_ts = time.time()
    neg_sync_every_s = float(cfg.get("SYNC_EVERY_SECONDS", 600.0))
    if pending_pool:
        with neg_ckpt_path.open("a", encoding="utf-8") as neg_fh:
            for b_start in range(0, len(pending_pool), eval_bs):
                batch_rows = pending_pool[b_start : b_start + eval_bs]
                batch_items = [
                    (data_root / str(r["image"]), format_user_prompt(prompt_spec, str(r["question"])), "orig")
                    for r in batch_rows
                ]
                outs = _generate_batch(
                    model,
                    processor,
                    batch_items,
                    prompt_spec["system"],
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=neg_temp,
                    top_p=0.95,
                )
                for row, (raw_txt, hit_lim, _) in zip(batch_rows, outs):
                    parsed = parse_response(raw_txt, parser_mode=parser_mode, hit_token_limit=hit_lim)
                    rec = {"id": str(row["id"]), "answer": parsed.answer}
                    neg_done_by_id[rec["id"]] = rec
                    neg_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                neg_fh.flush()
                try:
                    os.fsync(neg_fh.fileno())
                except OSError:
                    pass
                if sync_on_ckpt and neg_sync_every_s > 0 and (time.time() - last_neg_sync_ts) >= neg_sync_every_s:
                    _sync_simpo_progress(f"neg_{len(neg_done_by_id)}")
                    last_neg_sync_ts = time.time()
    neg_preds = [neg_done_by_id[str(r["id"])] for r in pool_rows]
    print(f"[train_simpo] Ready {len(neg_preds)} on-policy negatives in {time.time() - t0:.1f}s (generated {len(pending_pool)} new)", flush=True)

    # Phase 2: Score negatives against `train` gold with exact mmBERT Layer-17 F1
    scored_neg = score_predictions(pool_rows, neg_preds, out_dir=out_dir / "neg_scoring", lang="en", phase="train_neg")
    f1_by_id = {
        str(r["id"]): float(r.get("BERTScore-F1", r.get("f1", 0.0)))
        for r in scored_neg["per_sample"]
    }
    neg_by_id = {str(r["id"]): str(r["answer"]).strip() for r in neg_preds}
    max_neg_f1 = float(cfg.get("SIMPO_MAX_NEG_F1", 0.87))

    pairs: list[dict[str, Any]] = []
    for row in pool_rows:
        rid = str(row["id"])
        gold_ans = str(row["answer"]).strip()
        neg_ans = neg_by_id.get(rid, "").strip()
        f1 = f1_by_id.get(rid, 1.0)
        if neg_ans and neg_ans != gold_ans and (f1 < max_neg_f1 or run_mode == "smoke"):
            pairs.append(
                {
                    "id": rid,
                    "image": str(row["image"]),
                    "question": str(row["question"]),
                    "chosen": gold_ans,
                    "rejected": neg_ans,
                    "neg_f1": round(f1, 6),
                }
            )
    print(
        f"[train_simpo] Selected {len(pairs)}/{len(pool_rows)} hard-negative pairs (neg_f1 < {max_neg_f1}).",
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 3: Reference-free SimPO optimization
    model.enable_input_require_grads()
    if bool(cfg.get("GRAD_CHECKPOINTING", True)):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    beta = float(cfg.get("SIMPO_BETA", 2.0))
    gamma = float(cfg.get("SIMPO_GAMMA", 0.5))
    sft_weight = float(cfg.get("SIMPO_SFT_WEIGHT", 0.2))
    mdpo_visual_weight = float(cfg.get("MDPO_VISUAL_WEIGHT", 0.0))
    base_lr = float(cfg.get("LEARNING_RATE", 1e-5))
    grad_accum = max(1, int(cfg.get("GRAD_ACCUM", 8)))
    total_steps = max(1, math.ceil(max(1, len(pairs)) / grad_accum))
    warmup_steps = int(round(total_steps * float(cfg.get("WARMUP_RATIO", 0.1))))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01
    )
    device = next(model.parameters()).device
    model.train()
    optimizer.zero_grad()

    losses: list[float] = []
    step = 0
    start_pair_idx = 0
    if resume_ckpt_dir is not None:
        st_simpo = _load_trainer_state(resume_ckpt_dir)
        if st_simpo:
            start_pair_idx = int(st_simpo.get("next_pair_idx", 0))
            step = int(st_simpo.get("step", 0))
            if isinstance(st_simpo.get("losses"), list):
                losses = [float(x) for x in st_simpo["losses"]]
            opt_path = resume_ckpt_dir / "optimizer.pt"
            if opt_path.exists():
                optimizer.load_state_dict(torch.load(str(opt_path), map_location="cpu"))
            print(f"[train_simpo] Restored checkpoint: next_pair_idx={start_pair_idx}/{len(pairs)} step={step}", flush=True)

    ckpt_every_steps = max(1, int(cfg.get("SAVE_CHECKPOINT_EVERY_STEPS", 15)))
    ckpt_every_seconds = float(cfg.get("SAVE_CHECKPOINT_EVERY_SECONDS", 900.0))
    last_simpo_ckpt_ts = time.time()

    for idx, pair in enumerate(pairs, 1):
        if idx <= start_pair_idx:
            continue
        img = _load_image_variant(data_root / pair["image"])
        lp_w = _seq_avg_logp(model, processor, img, prompt_spec, pair["question"], pair["chosen"], device)
        lp_l = _seq_avg_logp(model, processor, img, prompt_spec, pair["question"], pair["rejected"], device)
        lp_w_corrupt = (
            _seq_avg_logp(
                model,
                processor,
                _corrupt_image_for_mdpo(img),
                prompt_spec,
                pair["question"],
                pair["chosen"],
                device,
            )
            if mdpo_visual_weight > 0.0
            else None
        )
        loss_raw = compute_mdpo_total_loss(
            lp_w,
            lp_l,
            corrupt_chosen_avg_logp=lp_w_corrupt,
            beta=beta,
            gamma=gamma,
            sft_weight=sft_weight,
            mdpo_visual_weight=mdpo_visual_weight,
        )
        loss = loss_raw / grad_accum
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SimPO/mDPO loss at pair {idx}")
        loss.backward()
        losses.append(float(loss_raw.item()))
        del lp_w, lp_l, lp_w_corrupt, loss_raw, loss

        if idx % grad_accum == 0 or idx == len(pairs):
            cur_lr = _cosine_lr(step, total_steps, base_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % 10 == 0 or idx == len(pairs):
                avg_l = sum(losses[-grad_accum:]) / max(1, len(losses[-grad_accum:]))
                print(f"[train_simpo] step={step}/{total_steps} lr={cur_lr:.2e} loss={avg_l:.4f}", flush=True)
            should_save = (step % ckpt_every_steps == 0) or (
                ckpt_every_seconds > 0 and (time.time() - last_simpo_ckpt_ts) >= ckpt_every_seconds
            )
            if should_save and idx < len(pairs):
                (ckpt_latest_dir / "adapter").mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_latest_dir / "adapter"))
                torch.save(optimizer.state_dict(), str(ckpt_latest_dir / "optimizer.pt"))
                _save_trainer_state(
                    ckpt_latest_dir,
                    {"next_pair_idx": idx, "step": step, "losses": losses},
                )
                last_simpo_ckpt_ts = time.time()
                if sync_on_ckpt:
                    _sync_simpo_progress(f"checkpoint_step_{step}")

    best_adapter_dir = out_dir / "best_adapter"
    model.save_pretrained(str(best_adapter_dir))
    processor.save_pretrained(str(best_adapter_dir))
    dev_loss = _eval_dev_loss(model, processor, dev_rows, data_root, prompt_spec, device) if dev_rows else None

    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": "train_simpo",
        "model_repo": model_repo,
        "init_adapter_from_job": init_job,
        "init_adapter_dir": str(init_adapter_dir),
        "pool_size": len(pool_rows),
        "hard_neg_pairs": len(pairs),
        "mdpo_visual_weight": mdpo_visual_weight,
        "optimizer_steps": step,
        "mean_simpo_loss": round(sum(losses) / max(1, len(losses)), 6) if losses else None,
        "final_dev_loss": round(dev_loss, 6) if dev_loss is not None else None,
        "elapsed_s": round(time.time() - t0, 2),
        "best_adapter_dir": str(best_adapter_dir),
        "config": cfg,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def compute_grpo_loss(
    group_logps: Any,
    group_ref_logps: Any,
    group_rewards: Any,
    kl_beta: float = 0.04,
):
    """Group Relative Policy Optimization (GRPO) loss with Schulman k3 KL penalty to frozen SFT reference."""
    if hasattr(group_logps, "detach"):
        import torch

        r = group_rewards.float()
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
        pg_loss = -(adv.detach() * group_logps).mean()
        diff = (group_ref_logps.detach() - group_logps).clamp(-10.0, 10.0)
        kl = (torch.exp(diff) - diff - 1.0).clamp(min=0.0).mean()
        return pg_loss + float(kl_beta) * kl

    # Pure-Python / NumPy fallback for CPU unit testing
    lps = [float(x) for x in group_logps]
    refs = [float(x) for x in group_ref_logps]
    rews = [float(x) for x in group_rewards]
    mean_r = sum(rews) / max(1, len(rews))
    var_r = sum((x - mean_r) ** 2 for x in rews) / max(1, len(rews))
    std_r = math.sqrt(var_r)
    advs = [(x - mean_r) / (std_r + 1e-6) for x in rews]
    pg = -sum(a * lp for a, lp in zip(advs, lps)) / max(1, len(lps))
    kls = []
    for ref_lp, lp in zip(refs, lps):
        d = max(-10.0, min(10.0, ref_lp - lp))
        kls.append(max(0.0, math.exp(d) - d - 1.0))
    kl = sum(kls) / max(1, len(kls))
    return pg + float(kl_beta) * kl


def run_train_grpo(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Online KL-anchored GRPO on `train` with exact mmBERT Layer-17 F1 + Precision-guard reward."""
    import gc
    import random
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("SEED", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    media_root = Path(os.environ.get("MMCQA_MEDIA_ROOT", "/tmp/mmcqa_media"))
    train_rows_all, data_root = ensure_split_data("train", media_root)
    dev_rows_all, _ = ensure_split_data("dev", media_root)

    run_mode = str(cfg.get("RUN_MODE", "smoke")).lower()
    if run_mode == "smoke":
        sample_n = int(cfg.get("SMOKE_TRAIN_N", 8))
        dev_rows = dev_rows_all[: int(cfg.get("SMOKE_N", 5))]
    else:
        sample_n = int(cfg.get("GRPO_TRAIN_N", 320))
        dev_rows = dev_rows_all[: int(cfg.get("DEV_LOSS_EVAL_N", 200))]

    group_size = max(2, int(cfg.get("GRPO_GROUP_SIZE", 4)))
    curriculum_mode = str(cfg.get("CURRICULUM_MODE", "ocr_and_cultural"))
    pool_rows = _select_curriculum_rows(train_rows_all, sample_n, mode=curriculum_mode, seed=seed)

    assets = load_hf_assets()
    base_key = cfg.get("BASE_MODEL_KEY", "qwen3_vl_32b")
    base_cfg = assets["base_models"].get(base_key, {})
    model_repo = cfg.get("MODEL_NAME") or base_cfg["repo_id"]
    model_rev = cfg.get("MODEL_REVISION") or base_cfg.get("revision")
    precision_mode = cfg.get("PRECISION_MODE", "bf16")
    dtype = torch.bfloat16 if precision_mode == "bf16" else torch.float16
    max_pixels = int(cfg.get("MAX_PIXELS", 401408))
    prompt_spec = resolve_prompt(cfg.get("PROMPT_KEY", "E1"))
    parser_mode = str(cfg.get("PARSER_MODE") or prompt_spec.get("parser", "plain"))

    try:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev, max_pixels=max_pixels)
    except TypeError:
        processor = AutoProcessor.from_pretrained(model_repo, revision=model_rev)

    model = AutoModelForImageTextToText.from_pretrained(
        model_repo,
        revision=model_rev,
        torch_dtype=dtype,
        attn_implementation=cfg.get("ATTN_IMPL", "sdpa"),
        device_map="auto",
    )

    init_job = cfg.get("ADAPTER_FROM_JOB")
    if not init_job:
        raise ValueError("train_grpo requires ADAPTER_FROM_JOB pointing to an SFT adapter.")
    subdir = str(cfg.get("ADAPTER_SUBDIR") or "").strip()
    rel_cands = [subdir] if subdir else ["best_adapter", "merged_adapter", "adapter"]
    init_adapter_dir = resolve_job_artifact(str(init_job), rel_cands)

    ckpt_latest_dir = out_dir / "checkpoint_latest"
    resume_ckpt_dir: Path | None = None
    if cfg.get("RESUME_CHECKPOINT_DIR"):
        cand_ckpt = Path(str(cfg["RESUME_CHECKPOINT_DIR"]))
        if (cand_ckpt / "adapter").exists():
            resume_ckpt_dir = cand_ckpt
    elif (ckpt_latest_dir / "adapter").exists():
        resume_ckpt_dir = ckpt_latest_dir

    if resume_ckpt_dir is not None:
        print(f"[train_grpo] Resuming trainable PEFT adapter from {resume_ckpt_dir / 'adapter'}", flush=True)
        model = PeftModel.from_pretrained(model, str(resume_ckpt_dir / "adapter"), is_trainable=True)
    else:
        model = PeftModel.from_pretrained(model, str(init_adapter_dir), is_trainable=True)

    sync_on_ckpt = bool(cfg.get("SYNC_ON_CHECKPOINT", True)) and run_mode != "smoke"

    def _sync_grpo(tag: str) -> None:
        try:
            from src.sync_io import sync_all

            rep = sync_all(out_dir, run_name=out_dir.name)
            print(f"[train_grpo] Sync ({tag}): {rep}", flush=True)
        except Exception as exc:
            print(f"[train_grpo] Sync ({tag}) warning: {exc}", flush=True)

    # Phase 1: Generate G on-policy rollouts per train item (incremental, crash-resilient)
    t0 = time.time()
    model.eval()
    eval_bs = max(1, int(cfg.get("EVAL_BATCH_SIZE", 8)))
    rollout_temp = float(cfg.get("GRPO_TEMPERATURE", 0.7))
    max_new = int(cfg.get("MAX_NEW_TOKENS", 128))
    rollout_ckpt = out_dir / "grpo_rollouts.jsonl"
    rollouts_by_id: dict[str, list[str]] = {}
    if rollout_ckpt.exists():
        for line in rollout_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rollouts_by_id[str(obj["id"])] = list(obj["rollouts"])

    pending_pool = [r for r in pool_rows if str(r["id"]) not in rollouts_by_id]
    last_sync_ts = time.time()
    sync_every_s = float(cfg.get("SYNC_EVERY_SECONDS", 600.0))
    if pending_pool:
        with rollout_ckpt.open("a", encoding="utf-8") as fh:
            for b_start in range(0, len(pending_pool), eval_bs):
                batch_rows = pending_pool[b_start : b_start + eval_bs]
                batch_items = [
                    (data_root / str(r["image"]), format_user_prompt(prompt_spec, str(r["question"])), "orig")
                    for r in batch_rows
                ]
                per_row_rollouts: list[list[str]] = [[] for _ in batch_rows]
                for g_idx in range(group_size):
                    cur_t = rollout_temp if g_idx > 0 else max(0.35, rollout_temp - 0.25)
                    outs = _generate_batch(
                        model,
                        processor,
                        batch_items,
                        prompt_spec["system"],
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=cur_t,
                        top_p=0.95,
                    )
                    for r_i, (raw_txt, hit_lim, _) in enumerate(outs):
                        parsed = parse_response(raw_txt, parser_mode=parser_mode, hit_token_limit=hit_lim)
                        per_row_rollouts[r_i].append(parsed.answer or "Unknown.")
                for row, r_list in zip(batch_rows, per_row_rollouts):
                    rid = str(row["id"])
                    rollouts_by_id[rid] = r_list
                    fh.write(json.dumps({"id": rid, "rollouts": r_list}, ensure_ascii=False) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
                if sync_on_ckpt and sync_every_s > 0 and (time.time() - last_sync_ts) >= sync_every_s:
                    _sync_grpo(f"rollouts_{len(rollouts_by_id)}")
                    last_sync_ts = time.time()
    print(f"[train_grpo] Ready {len(rollouts_by_id)}x{group_size} rollouts in {time.time() - t0:.1f}s", flush=True)

    # Phase 2: Exact mmBERT Layer-17 F1 + Precision-guard reward scoring
    flat_gold: list[dict[str, Any]] = []
    flat_preds: list[dict[str, Any]] = []
    for row in pool_rows:
        rid = str(row["id"])
        for g_idx, ans in enumerate(rollouts_by_id[rid]):
            syn_id = f"{rid}__g{g_idx}"
            flat_gold.append({"id": syn_id, "answer": str(row["answer"]).strip()})
            flat_preds.append({"id": syn_id, "answer": ans})
    scored = score_predictions(flat_gold, flat_preds, out_dir=out_dir / "grpo_scoring", lang="en", phase="train_grpo")
    score_by_syn = {str(r["id"]): r for r in scored["per_sample"]}

    prec_guard = float(cfg.get("GRPO_PRECISION_GUARD", 0.15))
    min_spread = float(cfg.get("GRPO_MIN_REWARD_SPREAD", 0.008))
    groups: list[dict[str, Any]] = []
    for row in pool_rows:
        rid = str(row["id"])
        r_list = rollouts_by_id[rid]
        rewards: list[float] = []
        for g_idx in range(len(r_list)):
            s = score_by_syn.get(f"{rid}__g{g_idx}", {})
            f1 = float(s.get("BERTScore-F1", 0.0))
            p = float(s.get("BERTScore-P", f1))
            rec = float(s.get("BERTScore-R", f1))
            rewards.append(f1 - prec_guard * max(0.0, rec - p))
        if (max(rewards) - min(rewards) >= min_spread) or run_mode == "smoke":
            groups.append(
                {
                    "id": rid,
                    "image": str(row["image"]),
                    "question": str(row["question"]),
                    "rollouts": r_list,
                    "rewards": rewards,
                }
            )
    print(f"[train_grpo] Selected {len(groups)}/{len(pool_rows)} active groups (min_spread={min_spread}).", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2.5: Precompute frozen SFT reference log-probs once (0 extra VRAM copy)
    device = next(model.parameters()).device
    ref_logp_path = out_dir / "grpo_ref_logps.json"
    if ref_logp_path.exists():
        ref_logps_by_id: dict[str, list[float]] = json.loads(ref_logp_path.read_text(encoding="utf-8"))
    else:
        ref_logps_by_id = {}
        model.eval()
        with torch.no_grad():
            for grp in groups:
                img = _load_image_variant(data_root / grp["image"])
                ref_vals = [
                    float(_seq_avg_logp(model, processor, img, prompt_spec, grp["question"], ans, device).item())
                    for ans in grp["rollouts"]
                ]
                ref_logps_by_id[grp["id"]] = ref_vals
        ref_logp_path.write_text(json.dumps(ref_logps_by_id), encoding="utf-8")

    # Phase 3: KL-anchored GRPO updates with crash-resilient checkpointing
    model.enable_input_require_grads()
    if bool(cfg.get("GRAD_CHECKPOINTING", True)):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    kl_beta = float(cfg.get("GRPO_KL_BETA", 0.04))
    base_lr = float(cfg.get("LEARNING_RATE", 8e-6))
    grad_accum = max(1, int(cfg.get("GRAD_ACCUM", 8)))
    total_steps = max(1, math.ceil(max(1, len(groups)) / grad_accum))
    warmup_steps = int(round(total_steps * float(cfg.get("WARMUP_RATIO", 0.1))))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01
    )
    model.train()
    optimizer.zero_grad()

    losses: list[float] = []
    step = 0
    start_group_idx = 0
    if resume_ckpt_dir is not None:
        st_grpo = _load_trainer_state(resume_ckpt_dir)
        if st_grpo:
            start_group_idx = int(st_grpo.get("next_group_idx", 0))
            step = int(st_grpo.get("step", 0))
            if isinstance(st_grpo.get("losses"), list):
                losses = [float(x) for x in st_grpo["losses"]]
            opt_path = resume_ckpt_dir / "optimizer.pt"
            if opt_path.exists():
                optimizer.load_state_dict(torch.load(str(opt_path), map_location="cpu"))
            print(f"[train_grpo] Restored checkpoint: next_group_idx={start_group_idx}/{len(groups)} step={step}", flush=True)

    ckpt_every_steps = max(1, int(cfg.get("SAVE_CHECKPOINT_EVERY_STEPS", 10)))
    ckpt_every_seconds = float(cfg.get("SAVE_CHECKPOINT_EVERY_SECONDS", 900.0))
    last_ckpt_ts = time.time()

    for idx, grp in enumerate(groups, 1):
        if idx <= start_group_idx:
            continue
        img = _load_image_variant(data_root / grp["image"])
        lp_list = [
            _seq_avg_logp(model, processor, img, prompt_spec, grp["question"], ans, device)
            for ans in grp["rollouts"]
        ]
        group_logps = torch.stack(lp_list)
        group_ref = torch.tensor(ref_logps_by_id[grp["id"]], dtype=group_logps.dtype, device=device)
        group_rew = torch.tensor(grp["rewards"], dtype=torch.float32, device=device)
        loss_raw = compute_grpo_loss(group_logps, group_ref, group_rew, kl_beta=kl_beta)
        loss = loss_raw / grad_accum
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite GRPO loss at group {idx}")
        loss.backward()
        losses.append(float(loss_raw.item()))
        del lp_list, group_logps, group_ref, group_rew, loss_raw, loss

        if idx % grad_accum == 0 or idx == len(groups):
            cur_lr = _cosine_lr(step, total_steps, base_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % 5 == 0 or idx == len(groups):
                avg_l = sum(losses[-grad_accum:]) / max(1, len(losses[-grad_accum:]))
                print(f"[train_grpo] step={step}/{total_steps} lr={cur_lr:.2e} loss={avg_l:.4f}", flush=True)
            should_save = (step % ckpt_every_steps == 0) or (
                ckpt_every_seconds > 0 and (time.time() - last_ckpt_ts) >= ckpt_every_seconds
            )
            if should_save and idx < len(groups):
                (ckpt_latest_dir / "adapter").mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_latest_dir / "adapter"))
                torch.save(optimizer.state_dict(), str(ckpt_latest_dir / "optimizer.pt"))
                _save_trainer_state(
                    ckpt_latest_dir,
                    {"next_group_idx": idx, "step": step, "losses": losses},
                )
                last_ckpt_ts = time.time()
                if sync_on_ckpt:
                    _sync_grpo(f"checkpoint_step_{step}")

    best_adapter_dir = out_dir / "best_adapter"
    model.save_pretrained(str(best_adapter_dir))
    processor.save_pretrained(str(best_adapter_dir))
    dev_loss = _eval_dev_loss(model, processor, dev_rows, data_root, prompt_spec, device) if dev_rows else None

    manifest = {
        "run_id": out_dir.name,
        "timestamp_utc": utc_now_iso(),
        "mode": "train_grpo",
        "model_repo": model_repo,
        "init_adapter_from_job": init_job,
        "init_adapter_dir": str(init_adapter_dir),
        "pool_size": len(pool_rows),
        "active_groups": len(groups),
        "group_size": group_size,
        "kl_beta": kl_beta,
        "precision_guard": prec_guard,
        "optimizer_steps": step,
        "mean_grpo_loss": round(sum(losses) / max(1, len(losses)), 6) if losses else None,
        "final_dev_loss": round(dev_loss, 6) if dev_loss is not None else None,
        "elapsed_s": round(time.time() - t0, 2),
        "best_adapter_dir": str(best_adapter_dir),
        "config": cfg,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
