#!/usr/bin/env python3
"""Utilities for visual-token Query Head ablation in HAWK/VLMEvalKit."""
from __future__ import annotations
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_gpu_ids(value: str) -> list[str]:
    gpu_ids = [item.strip() for item in value.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id, e.g. 0 or 0,1")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"duplicate GPU ids in --gpus: {value}")
    return gpu_ids


def make_run_prefix(task: str, layer: int, head: int, requested: str | None) -> str:
    if requested:
        return requested
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{task}_L{layer:02d}_H{head:02d}_visual_key_{stamp}"


def write_sitecustomize(directory: Path) -> Path:
    """Write a temporary SDPA patch, loaded only in the ablation evaluation process."""
    directory.mkdir(parents=True, exist_ok=True)
    sitecustomize = directory / "sitecustomize.py"
    source = r"""
import os

if os.environ.get("HAWK_VISUAL_ABLATION_ENABLE") == "1":
    import torch
    import torch.nn.functional as _F
    import hawk.integration as _hawk_integration

    if not getattr(_hawk_integration, "_visual_key_ablation_wrapped", False):
        _original_configure_model = _hawk_integration.configure_model
        _original_sdpa = _F.scaled_dot_product_attention

        def _configure_model_with_visual_key_ablation(model, config=None):
            result = _original_configure_model(model, config)
            if getattr(model, "_hawk_visual_ablation_installed", False):
                return result

            layer_index = int(os.environ["HAWK_ABLATION_LAYER"])
            head_index = int(os.environ["HAWK_ABLATION_HEAD"])
            inner = getattr(model, "model", None)
            language_model = getattr(inner, "language_model", None)
            layers = getattr(language_model, "layers", None)
            if layers is None:
                raise RuntimeError("Cannot locate model.model.language_model.layers")
            if not 0 <= layer_index < len(layers):
                raise IndexError(f"layer={layer_index} out of range [0, {len(layers)-1}]")

            attention = getattr(layers[layer_index], "self_attn", None)
            if attention is None:
                raise RuntimeError(f"Layer {layer_index} has no self_attn")
            num_heads = int(getattr(attention, "num_heads", 0))
            if num_heads <= 0:
                text_config = getattr(getattr(model, "config", None), "text_config", None)
                num_heads = int(getattr(text_config, "num_attention_heads", 0))
            if num_heads <= 0 or not 0 <= head_index < num_heads:
                raise IndexError(f"Invalid Query Head {head_index}; num_heads={num_heads}")

            model_config = getattr(model, "config", None)
            visual_token_ids = set()
            for attr in ("image_token_id", "video_token_id"):
                token_id = getattr(model_config, attr, None)
                if token_id is None:
                    token_id = getattr(getattr(model_config, "text_config", None), attr, None)
                if token_id is not None:
                    visual_token_ids.add(int(token_id))
            # Qwen2.5-VL fallback IDs: <|image_pad|>, <|video_pad|>.
            if not visual_token_ids:
                visual_token_ids = {151655, 151656}

            state = {
                "visual_mask": None, "active": False, "sdpa_calls": 0,
                "masked_calls": 0, "visual_token_count": 0,
            }

            def _model_pre_hook(module, args, kwargs):
                ids = kwargs.get("input_ids")
                if ids is None and args:
                    ids = args[0]
                if ids is None:
                    return
                ids = ids.detach()
                current = torch.zeros_like(ids, dtype=torch.bool)
                for token_id in visual_token_ids:
                    current |= ids.eq(token_id)
                past = kwargs.get("past_key_values")
                if past is None:
                    state["visual_mask"] = current
                else:
                    previous = state.get("visual_mask")
                    if previous is None or current.shape[-1] >= previous.shape[-1]:
                        state["visual_mask"] = current
                    else:
                        if current.shape[0] != previous.shape[0]:
                            raise RuntimeError("Batch size changed while extending visual mask")
                        state["visual_mask"] = torch.cat([previous, current], dim=-1)
                state["visual_token_count"] = int(state["visual_mask"].sum().item())

            def _layer_pre_hook(module, args):
                state["active"] = True

            def _layer_post_hook(module, args, output):
                state["active"] = False

            def _allowed_before_visual_mask(attn_mask, batch, heads, q_len, k_len, device, is_causal):
                if attn_mask is None:
                    allowed = torch.ones((1, 1, q_len, k_len), dtype=torch.bool, device=device)
                elif attn_mask.dtype == torch.bool:
                    allowed = attn_mask.to(device=device)
                else:
                    allowed = torch.isfinite(attn_mask)
                try:
                    allowed = torch.broadcast_to(allowed, (batch, heads, q_len, k_len))
                except RuntimeError as exc:
                    shape = tuple(attn_mask.shape) if attn_mask is not None else None
                    raise RuntimeError(f"SDPA mask shape {shape} not broadcastable to {(batch,heads,q_len,k_len)}") from exc
                if is_causal:
                    # SDPA is_causal uses upper-left causal alignment for non-square Q/K.
                    causal = torch.ones((q_len, k_len), dtype=torch.bool, device=device).tril()
                    allowed = allowed & causal.view(1, 1, q_len, k_len)
                return allowed

            def _patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                              is_causal=False, scale=None, enable_gqa=False):
                if not state["active"]:
                    return _original_sdpa(
                        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
                    )

                state["sdpa_calls"] += 1
                if query.ndim != 4 or key.ndim != 4:
                    raise RuntimeError(f"Expected Q/K [B,H,S,D], got {tuple(query.shape)} / {tuple(key.shape)}")
                batch, query_heads, q_len, _ = query.shape
                key_len = key.shape[-2]
                if query_heads != num_heads:
                    raise RuntimeError(f"SDPA Query Heads={query_heads}, module num_heads={num_heads}")

                visual_mask = state.get("visual_mask")
                if visual_mask is None:
                    raise RuntimeError("No input_ids-derived visual-token mask at target SDPA")
                visual_mask = visual_mask.to(device=query.device, dtype=torch.bool)
                if visual_mask.shape[0] != batch:
                    raise RuntimeError(f"Visual mask batch={visual_mask.shape[0]}, SDPA batch={batch}")
                mask_len = visual_mask.shape[-1]
                if mask_len < key_len:
                    # Extra cached-generation positions are newly generated text tokens.
                    visual_mask = torch.cat([
                        visual_mask,
                        torch.zeros((batch, key_len-mask_len), dtype=torch.bool, device=query.device)
                    ], dim=-1)
                elif mask_len > key_len:
                    raise RuntimeError(
                        f"Visual mask length {mask_len} > SDPA Key length {key_len}; "
                        "refusing unsafe position alignment"
                    )
                if not bool(visual_mask.any()):
                    raise RuntimeError("No image/video token IDs found in input_ids")

                allowed = _allowed_before_visual_mask(
                    attn_mask, batch, query_heads, q_len, key_len, query.device, is_causal
                )
                text_allowed = allowed[:, head_index, :, :] & (~visual_mask[:, None, :])
                no_text_key = ~text_allowed.any(dim=-1)  # [B,Q], avoid all -inf rows

                # Broadcastable additive mask: only the selected Query Head's visual Keys
                # receive -inf. All other heads and text Keys retain their original logits.
                visual_bias = torch.zeros(
                    (batch, query_heads, 1, key_len), dtype=query.dtype, device=query.device
                )
                visual_bias[:, head_index, 0, :] = torch.where(
                    visual_mask,
                    torch.full_like(visual_mask, float("-inf"), dtype=query.dtype),
                    torch.zeros_like(visual_mask, dtype=query.dtype),
                )

                if attn_mask is None:
                    combined_mask = visual_bias
                elif attn_mask.dtype == torch.bool:
                    additive = torch.zeros_like(attn_mask, dtype=query.dtype)
                    additive = additive.masked_fill(~attn_mask, float("-inf"))
                    combined_mask = additive + visual_bias
                else:
                    combined_mask = attn_mask + visual_bias.to(dtype=attn_mask.dtype)

                output = _original_sdpa(
                    query, key, value, attn_mask=combined_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
                )
                if bool(no_text_key.any()):
                    output = output.clone()
                    output[:, head_index, :, :] = output[:, head_index, :, :].masked_fill(
                        no_text_key.unsqueeze(-1), 0
                    )
                state["masked_calls"] += 1
                return output

            model_handle = model.register_forward_pre_hook(_model_pre_hook, with_kwargs=True)
            layer_pre_handle = attention.register_forward_pre_hook(_layer_pre_hook)
            layer_post_handle = attention.register_forward_hook(_layer_post_hook)
            _F.scaled_dot_product_attention = _patched_sdpa

            model._hawk_visual_ablation_handles = (model_handle, layer_pre_handle, layer_post_handle)
            model._hawk_visual_ablation_state = state
            model._hawk_visual_ablation_installed = True
            print(
                "[HAWK visual-key ablation] installed "
                f"L{layer_index} H{head_index}; visual IDs={sorted(visual_token_ids)}; "
                "masking SDPA logits before Softmax",
                flush=True,
            )
            return result

        _hawk_integration.configure_model = _configure_model_with_visual_key_ablation
        _hawk_integration._visual_key_ablation_wrapped = True
"""
    sitecustomize.write_text(source, encoding="utf-8")
    return sitecustomize


def run_hawk_evaluation(
    project_root: Path, *, task: str, model_path: Path, gpu_ids: list[str],
    run_name: str, limit: int | None = None, num_processes: int | None = None,
    skip_data_download: bool = False, dry_run: bool = False,
    ablation: tuple[int, int] | None = None, patch_dir: Path | None = None,
) -> None:
    """Call HAWK evaluator with pruning disabled and optional visual-key ablation."""
    command = [
        sys.executable, str(project_root / "scripts" / "evaluate.py"),
        "--task", task, "--pruning_ratio", "0.0", "--model_path", str(model_path),
        "--gpus", ",".join(gpu_ids), "--run_name", run_name,
    ]
    if num_processes is not None:
        command += ["--num_processes", str(num_processes)]
    if limit is not None:
        command += ["--limit", str(limit)]
    if skip_data_download:
        command.append("--skip_data_download")
    if dry_run:
        command.append("--dry_run")

    env = os.environ.copy()
    if ablation is not None:
        if patch_dir is None:
            raise ValueError("patch_dir is required for visual-key ablation")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(patch_dir), str(project_root / "src"), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        env["HAWK_VISUAL_ABLATION_ENABLE"] = "1"
        env["HAWK_ABLATION_LAYER"] = str(ablation[0])
        env["HAWK_ABLATION_HEAD"] = str(ablation[1])
    else:
        for key in ("HAWK_VISUAL_ABLATION_ENABLE", "HAWK_ABLATION_LAYER", "HAWK_ABLATION_HEAD"):
            env.pop(key, None)

    print("\n[HAWK evaluation command]", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=project_root, env=env, check=True)


def discover_score_files(result_dir: Path) -> list[str]:
    if not result_dir.exists():
        return []
    return sorted(
        str(path.resolve()) for path in result_dir.rglob("*")
        if path.is_file() and any(token in path.name.lower() for token in ("acc", "score"))
    )


def extract_realworldqa_accuracy(result_dir: Path) -> float | None:
    candidates = [
        path for path in result_dir.rglob("*.csv") if "acc" in path.name.lower()
    ] if result_dir.exists() else []
    for path in sorted(candidates):
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                continue
            normalized = {
                str(key).strip().lower(): key for key in rows[0].keys() if key is not None
            }
            overall_key = normalized.get("overall")
            if overall_key is None:
                continue
            split_key = normalized.get("split")
            selected = None
            if split_key is not None:
                selected = next((
                    row for row in rows
                    if str(row.get(split_key, "")).strip().lower() in {"none", "overall", "nan", ""}
                ), None)
            if selected is None:
                selected = rows[0]
            value = float(selected[overall_key])
            if value < 0:
                continue
            return value * 100.0 if value <= 1.0 else value
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def write_experiment_manifest(
    path: Path, *, task: str, layer: int, head: int, model_path: Path,
    baseline_dir: Path, ablated_dir: Path, limit: int | None,
) -> None:
    payload: dict[str, Any] = {
        "task": task,
        "model_path": str(model_path),
        "pruning_ratio": 0.0,
        "keep_ratio": 1.0,
        "ablation": {
            "type": "visual_key_attention_mask",
            "layer": layer,
            "query_head": head,
            "masked_tokens": ["image_pad", "video_pad"],
            "location": "SDPA attention mask/logits before Softmax",
            "preserved": "text Key positions and all non-selected Query Heads",
        },
        "limit": limit,
        "baseline_result_dir": str(baseline_dir),
        "baseline_native_score_files": discover_score_files(baseline_dir),
        "baseline_accuracy_percent": extract_realworldqa_accuracy(baseline_dir),
        "ablated_result_dir": str(ablated_dir),
        "ablated_native_score_files": discover_score_files(ablated_dir),
        "ablated_accuracy_percent": extract_realworldqa_accuracy(ablated_dir),
        "accuracy_drop_percentage_points": None,
        "note": "Verify visual-token mask length/alignment and SDPA interception in the first smoke test.",
    }
    a, b = payload["baseline_accuracy_percent"], payload["ablated_accuracy_percent"]
    if a is not None and b is not None:
        payload["accuracy_drop_percentage_points"] = round(a - b, 6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
