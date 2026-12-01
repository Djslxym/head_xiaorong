"""VLMEvalKit adapter for HAWK with per-sample dynamic ChartQA Head weights.

ChartQA local TSV format:
    index, image_path, question, answer, split

The prediction file is expected to contain:
    sample_ids: ["2000", ..., "2499"]
    predicted_weights: Tensor[500, 28]

Sample IDs are resolved using BOTH the image filename and question text. This
is necessary because ChartQA image filenames are hashes and one chart may have
multiple questions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from .config import HawkConfig
from .integration import configure_model, get_last_pruning_stats


def _normalize_text(value: str) -> str:
    """Normalize whitespace and case for robust question matching."""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _image_stem(value: Any) -> str:
    """Return the filename stem from a local path or URL-like image value."""
    text = str(value or "").split("?", 1)[0]
    return Path(text).stem.lower()


def _load_chartqa_id_map(data_file: str) -> dict[str, list[tuple[int, str]]]:
    """Build image-stem -> [(sample index, normalized question), ...]."""
    path = Path(data_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ChartQA TSV not found: {path}")

    result: dict[str, list[tuple[int, str]]] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"index", "image_path", "question"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                f"ChartQA TSV 缺少必要列: {sorted(missing)}; "
                f"实际列: {reader.fieldnames}"
            )

        for row in reader:
            try:
                sample_id = int(row["index"])
            except (TypeError, ValueError):
                continue

            stem = _image_stem(row["image_path"])
            question = _normalize_text(row["question"])
            if not stem or not question:
                continue
            result.setdefault(stem, []).append((sample_id, question))

    return result


def _get_sample_id(
    message: list[dict[str, Any]],
    image_question_map: dict[str, list[tuple[int, str]]],
) -> int | None:
    """Resolve ChartQA row index from image hash + question in the prompt."""
    image_stems = [
        _image_stem(part.get("value", ""))
        for part in message
        if part.get("type") == "image"
    ]
    image_stems = [stem for stem in image_stems if stem]

    message_text = _normalize_text(
        "\n".join(
            str(part.get("value", ""))
            for part in message
            if part.get("type") == "text"
        )
    )

    matches: list[int] = []
    for stem in image_stems:
        for sample_id, question in image_question_map.get(stem, []):
            if question and question in message_text:
                matches.append(sample_id)

    matches = sorted(set(matches))
    if len(matches) == 1:
        return matches[0]

    # A fallback is safe only if this image occurs in exactly one TSV row.
    if not matches and len(image_stems) == 1:
        candidates = image_question_map.get(image_stems[0], [])
        if len(candidates) == 1:
            return candidates[0][0]

    if len(matches) > 1:
        raise RuntimeError(
            "ChartQA 样本 ID 匹配到多个候选项: "
            f"{matches[:10]}。请检查 VLMEvalKit 传入的 question 文本。"
        )
    return None


def _load_dynamic_weights(
    prediction_path: str,
) -> dict[int, tuple[float, ...]]:
    """Load per-sample predicted Head weights."""
    path = Path(prediction_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        raise FileNotFoundError(f"Dynamic prediction file not found: {path}")

    print(f"[HAWK ChartQA Dynamic] Loading predictions: {path}", flush=True)

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        data = torch.load(path, map_location="cpu")

    if not isinstance(data, dict):
        raise TypeError("预测文件必须是包含 sample_ids 和预测权重的字典")
    if "sample_ids" not in data:
        raise KeyError("预测文件缺少 sample_ids")

    sample_ids = [int(x) for x in data["sample_ids"]]

    prediction_keys = (
        "predicted_weights",
        "predictions",
        "test_predictions",
        "weights",
    )
    predictions = None
    for key in prediction_keys:
        if key in data:
            candidate = torch.as_tensor(data[key])
            if candidate.ndim == 2:
                predictions = candidate
                break

    if predictions is None:
        for key, value in data.items():
            try:
                candidate = torch.as_tensor(value)
            except (TypeError, ValueError):
                continue
            if candidate.ndim == 2 and candidate.shape[1] == 28:
                predictions = candidate
                print(
                    f"[HAWK ChartQA Dynamic] Found prediction tensor: {key}",
                    flush=True,
                )
                break

    if predictions is None:
        raise ValueError("预测文件中没有找到形状为 N×28 的权重张量")
    if predictions.shape != (len(sample_ids), 28):
        raise ValueError(
            f"预测权重形状错误: sample_ids={len(sample_ids)}, "
            f"predictions={tuple(predictions.shape)}"
        )
    if not torch.isfinite(predictions).all():
        raise ValueError("预测权重包含 NaN 或 Inf")
    if (predictions < 0).any():
        raise ValueError("预测权重包含负数")
    if not torch.allclose(
        predictions.sum(dim=1),
        torch.ones(predictions.shape[0]),
        atol=1e-4,
    ):
        raise ValueError("预测权重存在行和不为 1 的样本")

    result: dict[int, tuple[float, ...]] = {}
    for sample_id, weights in zip(sample_ids, predictions):
        if sample_id in result:
            raise ValueError(f"预测文件存在重复 sample_id: {sample_id}")
        result[sample_id] = tuple(float(x) for x in weights.tolist())

    expected_ids = set(range(2000, 2500))
    actual_ids = set(result)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            "ChartQA 预测文件 ID 范围不符合预期。"
            f"缺失前几个: {missing[:10]}, 多余前几个: {extra[:10]}"
        )

    print(
        f"[HAWK ChartQA Dynamic] Loaded {len(result)} samples, "
        f"{predictions.shape[1]} Heads, IDs 2000-2499",
        flush=True,
    )
    return result


class HawkQwen2VLChat:
    """Factory-compatible HAWK wrapper around VLMEvalKit's Qwen2VLChat."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        from vlmeval.vlm.qwen2_vl.model import Qwen2VLChat

        class _ConfiguredHawkQwen2VLChat(Qwen2VLChat):

            def __init__(
                self,
                *model_args: Any,
                hawk_keep_ratio: float = 0.2,
                hawk_head_weights: list[float] | tuple[float, ...] | None = None,
                hawk_score_normalization: str = "l2",
                hawk_min_visual_tokens: int = 1,
                hawk_trace_path: str | None = None,
                hawk_dynamic_weights_path: str | None = (
                    "outputs/chartqa_head_predictor/test_predictions.pt"
                ),
                hawk_chartqa_data_file: str = (
                    "data/vlmeval/ChartQA_TEST_local.tsv"
                ),
                **model_kwargs: Any,
            ) -> None:
                self._hawk_keep_ratio = hawk_keep_ratio
                self._hawk_trace_path = hawk_trace_path
                self._hawk_chartqa_data_file = hawk_chartqa_data_file

                super().__init__(*model_args, **model_kwargs)
                self.model.to("cuda")

                configure_model(
                    self.model,
                    HawkConfig(
                        keep_ratio=hawk_keep_ratio,
                        **(
                            {"head_weights": tuple(hawk_head_weights)}
                            if hawk_head_weights is not None
                            else {}
                        ),
                        score_normalization=hawk_score_normalization,
                        min_visual_tokens=hawk_min_visual_tokens,
                    ),
                )

                self._hawk_dynamic_weights = None
                self._hawk_chartqa_id_map = None

                if (
                    hawk_dynamic_weights_path
                    and os.environ.get("HAWK_DISABLE_DYNAMIC_WEIGHTS", "0") != "1"
                ):
                    self._hawk_dynamic_weights = _load_dynamic_weights(
                        hawk_dynamic_weights_path
                    )
                    self._hawk_chartqa_id_map = _load_chartqa_id_map(
                        hawk_chartqa_data_file
                    )

            def _restore_original_prompt_for_vlmeval(
                self,
                original_generate: Any,
                *generate_args: Any,
                **generate_kwargs: Any,
            ) -> torch.Tensor:
                generated = original_generate(*generate_args, **generate_kwargs)
                stats = get_last_pruning_stats(self.model)
                input_ids = generate_kwargs.get("input_ids")

                if (
                    stats is None
                    or input_ids is None
                    or generated.ndim != 2
                    or input_ids.ndim != 2
                ):
                    return generated

                kept_prompt = int(stats["kept_total_tokens"])
                generated_only = generated[:, kept_prompt:]
                return torch.cat(
                    [input_ids.to(generated.device), generated_only],
                    dim=1,
                )

            def generate_inner_transformers(
                self,
                message: list[dict[str, Any]],
                dataset: str | None = None,
            ) -> str:
                original_generate = self.model.generate
                hawk_model = self.model.model
                original_config = hawk_model._hawk_config

                is_chartqa = (
                    dataset is not None
                    and "chartqa" in str(dataset).lower()
                )
                sample_id = None
                dynamic_weights = None

                if is_chartqa and self._hawk_dynamic_weights is not None:
                    sample_id = _get_sample_id(
                        message,
                        self._hawk_chartqa_id_map or {},
                    )
                    if sample_id is None:
                        raise RuntimeError(
                            "无法根据 ChartQA 图片文件名和问题文本识别样本 ID"
                        )
                    dynamic_weights = self._hawk_dynamic_weights.get(sample_id)
                    if dynamic_weights is None:
                        raise RuntimeError(
                            f"预测文件中找不到 ChartQA 样本 {sample_id} 的动态权重"
                        )

                try:
                    if dynamic_weights is not None:
                        hawk_model._hawk_config = replace(
                            original_config,
                            head_weights=dynamic_weights,
                        )
                        print(
                            f"[HAWK ChartQA Dynamic] sample_id={sample_id}, "
                            f"heads={len(dynamic_weights)}, "
                            f"keep_ratio={original_config.keep_ratio}",
                            flush=True,
                        )

                    def generate_with_original_prompt(
                        *generate_args: Any,
                        **generate_kwargs: Any,
                    ) -> torch.Tensor:
                        return self._restore_original_prompt_for_vlmeval(
                            original_generate,
                            *generate_args,
                            **generate_kwargs,
                        )

                    self.model.generate = generate_with_original_prompt
                    response = super().generate_inner_transformers(
                        message,
                        dataset=dataset,
                    )
                finally:
                    self.model.generate = original_generate
                    hawk_model._hawk_config = original_config

                self._write_hawk_trace(
                    message, dataset, response, sample_id
                )
                return response

            def _write_hawk_trace(
                self,
                message: list[dict[str, Any]],
                dataset: str | None,
                response: str,
                sample_id: int | None = None,
            ) -> None:
                if not self._hawk_trace_path:
                    return

                rank = int(os.environ.get("RANK", "0"))
                trace_base = Path(self._hawk_trace_path)
                trace_path = trace_base.with_name(
                    f"{trace_base.name}.rank{rank}.jsonl"
                )
                trace_path.parent.mkdir(parents=True, exist_ok=True)

                text_content = "\n".join(
                    str(part["value"])
                    for part in message
                    if part.get("type") == "text"
                )
                images = [
                    str(part["value"])
                    for part in message
                    if part.get("type") == "image"
                ]
                record = {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "question_sha256": hashlib.sha256(
                        text_content.encode()
                    ).hexdigest(),
                    "images": images,
                    "response": response,
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                    "pruning": get_last_pruning_stats(self.model),
                }
                with trace_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        return _ConfiguredHawkQwen2VLChat(*args, **kwargs)


class HawkLocalChartQADataset:
    """Factory for a local ChartQA TSV, restricted to row indices 2000-2499."""

    MODALITY = "IMAGE"

    def __init__(
        self,
        dataset: str,
        data_file: str,
        skip_noimg: bool = True,
    ) -> None:
        del dataset, data_file, skip_noimg

    def __new__(
        cls,
        dataset: str,
        data_file: str,
        skip_noimg: bool = True,
    ) -> Any:
        from vlmeval.dataset.image_vqa import ImageVQADataset
        from vlmeval.smp import load

        class _LocalChartQADataset(ImageVQADataset):
            def __init__(self) -> None:
                self._hawk_data_file = str(
                    Path(data_file).expanduser().resolve()
                )
                super().__init__(
                    dataset=dataset,
                    skip_noimg=skip_noimg,
                )

            def load_data(self, dataset_name: str) -> Any:
                del dataset_name
                self.data_path = self._hawk_data_file
                data = load(self._hawk_data_file)

                if "index" not in data.columns:
                    raise RuntimeError("ChartQA TSV 缺少 index 列")
                if "image_path" not in data.columns:
                    raise RuntimeError("ChartQA TSV 缺少 image_path 列")

                data["index"] = data["index"].astype(int)
                data = data[
                    (data["index"] >= 2000)
                    & (data["index"] <= 2499)
                ].copy()

                # VLMEvalKit 的 ImageVQADataset 通常读取 image 列。
                # 保留 image_path，额外补充 image 兼容列。
                if "image" not in data.columns:
                    data["image"] = data["image_path"]

                data = data.reset_index(drop=True)
                if len(data) != 500:
                    raise RuntimeError(
                        f"ChartQA 测试集应为 500 条，实际为 {len(data)} 条"
                    )

                print(
                    "[HAWK ChartQA Dynamic] Test split: "
                    f"{len(data)} samples, index=2000~2499",
                    flush=True,
                )
                return data

        return _LocalChartQADataset()
