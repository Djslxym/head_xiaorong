#!/usr/bin/env python3
"""Run HAWK baseline or a single visual-key Query Head ablation.

The selected Query Head is prevented from attending to image/video tokens.
Its attention to text tokens and all other Query Heads are retained.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

from knockout_utils_realworld import (
    discover_score_files,
    extract_realworldqa_accuracy,
    parse_gpu_ids,
    run_hawk_evaluation,
    write_experiment_manifest,
    write_sitecustomize,
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_baseline_name(task: str, limit: int | None) -> str:
    sample_tag = f"n{limit}" if limit is not None else "full"
    return f"{task}_baseline_{sample_tag}_{_timestamp()}"


def _default_ablation_name(task: str, layer: int, head: int) -> str:
    return f"{task}_L{layer:02d}_H{head:02d}_visual_key_{_timestamp()}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a baseline, then visual-key ablation of one Qwen2.5-VL Query Head."
    )
    parser.add_argument("--mode", choices=["baseline", "ablation", "all"], default="ablation")
    parser.add_argument("--task", choices=["realworldqa"], default="realworldqa")
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--head", type=int, default=None)
    parser.add_argument("--model_path", type=Path, default=Path("models/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--num_processes", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--baseline_run_name", default=None)
    parser.add_argument("--skip_data_download", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    required = [
        project_root / "scripts" / "evaluate.py",
        project_root / "scripts" / "evaluate_vlmeval.sh",
        project_root / "src" / "hawk" / "vlmeval_adapter.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required HAWK files:\n  " + "\n  ".join(missing))

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.mode in {"ablation", "all"}:
        if args.layer is None or args.head is None:
            raise ValueError("--layer and --head are required for ablation/all")
        if args.layer < 0 or args.head < 0:
            raise ValueError("--layer and --head must be non-negative")

    gpu_ids = parse_gpu_ids(args.gpus)
    if args.num_processes is not None and not 1 <= args.num_processes <= len(gpu_ids):
        raise ValueError("--num_processes must be between 1 and the number of --gpus")

    model_path = args.model_path.expanduser()
    if not model_path.is_absolute():
        model_path = (project_root / model_path).resolve()
    if not args.dry_run and not model_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    results_root = project_root / "vlmeval_results"
    results_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "baseline":
        baseline_name = args.run_name or _default_baseline_name(args.task, args.limit)
        baseline_dir = results_root / baseline_name
        if baseline_dir.exists() and any(baseline_dir.iterdir()):
            raise FileExistsError(f"Baseline output exists and is not empty: {baseline_dir}")

        print("=" * 72)
        print("HAWK baseline only")
        print(f"Task: {args.task}")
        print(f"Model: {model_path}")
        print(f"GPUs: {','.join(gpu_ids)}")
        print("Pruning: disabled (pruning_ratio=0.0, keep_ratio=1.0)")
        print(f"Run name: {baseline_name}")
        print(f"Limit: {args.limit if args.limit is not None else 'full dataset'}")
        print("=" * 72)

        run_hawk_evaluation(
            project_root, task=args.task, model_path=model_path, gpu_ids=gpu_ids,
            run_name=baseline_name, limit=args.limit, num_processes=args.num_processes,
            skip_data_download=args.skip_data_download, dry_run=args.dry_run,
        )
        if not args.dry_run:
            accuracy = extract_realworldqa_accuracy(baseline_dir)
            metadata = {
                "task": args.task,
                "model_path": str(model_path),
                "pruning_ratio": 0.0,
                "limit": args.limit,
                "baseline_run_name": baseline_name,
                "baseline_result_dir": str(baseline_dir),
                "baseline_accuracy_percent": accuracy,
                "native_score_files": discover_score_files(baseline_dir),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            manifest = results_root / f"{baseline_name}_baseline_manifest.json"
            manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\nBaseline finished: {baseline_name}")
            print(f"Baseline directory: {baseline_dir}")
            print(f"Baseline manifest: {manifest}")
            print(f"Baseline Accuracy: {accuracy:.2f}%" if accuracy is not None else
                  "Baseline score CSV was not automatically recognized.")
        else:
            print(f"[dry-run] Baseline run name: {baseline_name}")
        return

    if args.mode == "all":
        baseline_name = args.baseline_run_name or _default_baseline_name(args.task, args.limit)
        baseline_dir = results_root / baseline_name
        if baseline_dir.exists() and any(baseline_dir.iterdir()):
            raise FileExistsError(f"Baseline output exists: {baseline_dir}")
        print(f"[1/2] Running baseline: {baseline_name}", flush=True)
        run_hawk_evaluation(
            project_root, task=args.task, model_path=model_path, gpu_ids=gpu_ids,
            run_name=baseline_name, limit=args.limit, num_processes=args.num_processes,
            skip_data_download=args.skip_data_download, dry_run=args.dry_run,
        )
    else:
        if not args.baseline_run_name:
            raise ValueError("ablation mode requires --baseline_run_name; run --mode baseline first")
        baseline_name = args.baseline_run_name
        baseline_dir = results_root / baseline_name
        if not args.dry_run and not baseline_dir.is_dir():
            raise FileNotFoundError(f"Baseline result directory not found: {baseline_dir}")
        if not args.dry_run:
            manifest = results_root / f"{baseline_name}_baseline_manifest.json"
            if manifest.is_file():
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                mismatches = []
                if saved.get("task") != args.task:
                    mismatches.append(f"task: {saved.get('task')} != {args.task}")
                saved_model = str(Path(saved.get("model_path", "")).expanduser().resolve())
                if saved_model != str(model_path.resolve()):
                    mismatches.append(f"model_path: {saved_model} != {model_path.resolve()}")
                if saved.get("limit") != args.limit:
                    mismatches.append(f"limit: {saved.get('limit')} != {args.limit}")
                if mismatches:
                    raise ValueError("Baseline configuration mismatch:\n  " + "\n  ".join(mismatches))
            else:
                print("WARNING: baseline manifest missing; compatibility cannot be verified.", flush=True)

    ablated_name = args.run_name or _default_ablation_name(args.task, args.layer, args.head)
    ablated_dir = results_root / ablated_name
    if ablated_dir.exists() and any(ablated_dir.iterdir()):
        raise FileExistsError(f"Ablation output exists and is not empty: {ablated_dir}")

    print("=" * 72)
    print("HAWK visual-key Query Head ablation")
    print(f"Task: {args.task}")
    print(f"Layer/Head: {args.layer}/{args.head} (zero-based)")
    print(f"Model: {model_path}")
    print(f"GPUs: {','.join(gpu_ids)}")
    print("Ablation: mask selected head's image/video Key positions before SDPA Softmax")
    print("Text Key positions and all other heads are retained")
    print("Pruning: disabled (pruning_ratio=0.0, keep_ratio=1.0)")
    print(f"Baseline: {baseline_name} (reused; not rerun)")
    print(f"Ablation run: {ablated_name}")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="hawk_visual_key_ablation_") as temp_dir:
        patch_dir = Path(temp_dir)
        write_sitecustomize(patch_dir)
        run_hawk_evaluation(
            project_root, task=args.task, model_path=model_path, gpu_ids=gpu_ids,
            run_name=ablated_name, limit=args.limit, num_processes=args.num_processes,
            skip_data_download=True, dry_run=args.dry_run,
            ablation=(args.layer, args.head), patch_dir=patch_dir,
        )

    if not args.dry_run:
        manifest_path = results_root / f"{ablated_name}_experiment.json"
        write_experiment_manifest(
            manifest_path, task=args.task, layer=args.layer, head=args.head,
            model_path=model_path, baseline_dir=baseline_dir,
            ablated_dir=ablated_dir, limit=args.limit,
        )
        baseline_accuracy = extract_realworldqa_accuracy(baseline_dir)
        ablated_accuracy = extract_realworldqa_accuracy(ablated_dir)
        print("\nVisual-key ablation finished.")
        print(f"Baseline directory: {baseline_dir}")
        print(f"Ablated directory: {ablated_dir}")
        print(f"Experiment manifest: {manifest_path}")
        print(f"Baseline Accuracy: {baseline_accuracy:.2f}%" if baseline_accuracy is not None else
              "Baseline Accuracy: not parsed")
        print(f"Ablated Accuracy: {ablated_accuracy:.2f}%" if ablated_accuracy is not None else
              "Ablated Accuracy: not parsed")
        if baseline_accuracy is not None and ablated_accuracy is not None:
            print(f"Accuracy drop: {baseline_accuracy - ablated_accuracy:+.2f} percentage points")
    else:
        print("[dry-run] Visual-key ablation command prepared; no model evaluation was run.")


if __name__ == "__main__":
    main()
