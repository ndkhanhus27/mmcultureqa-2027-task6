"""Load and validate pinned Hugging Face assets and prompts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ASSETS_PATH = ROOT / "configs" / "hf_assets.json"
PROMPTS_PATH = ROOT / "configs" / "prompts.json"


def load_hf_assets(path: Path = ASSETS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prompts(path: Path = PROMPTS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str | None) -> dict[str, Any]:
    actual = sha256_file(path)
    matched = True if not expected_sha256 else (actual.lower() == expected_sha256.lower())
    if not matched:
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return {"path": str(path), "sha256": actual, "expected": expected_sha256, "verified": matched}


def resolve_adapter_spec(adapter_key: str | None, assets: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Resolve a pinned adapter spec (e.g. 'E1', 'E3') with anti-footgun guards."""
    if not adapter_key:
        return None
    assets = assets or load_hf_assets()
    adapters = assets.get("adapters", {})
    if adapter_key not in adapters:
        raise KeyError(f"Unknown adapter key {adapter_key!r}. Available: {sorted(adapters)}")
    spec = dict(adapters[adapter_key])
    rev = spec.get("revision")
    if not rev or str(rev).strip().lower() == "main":
        raise ValueError(
            f"Adapter {adapter_key!r} must specify an explicit pinned revision SHA, never 'main'."
        )
    spec["key"] = adapter_key
    return spec


def resolve_prompt(prompt_key: str, prompts: dict[str, Any] | None = None) -> dict[str, Any]:
    prompts = prompts or load_prompts()
    if prompt_key not in prompts:
        raise KeyError(f"Unknown prompt key {prompt_key!r}. Available: {sorted(prompts)}")
    return dict(prompts[prompt_key])


def format_user_prompt(prompt_spec: dict[str, Any], question: str) -> str:
    return prompt_spec["user_template"].format(question=question.strip())
