"""VLMEvalKit adapters for HAWK with optional per-sample dynamic Head weights."""

from __future__ import annotations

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


def _normalize_text(value: Any) -> str:
    """Normalize question/prompt text for robust TSV-to-message matching."""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", text)


def _image_stem(value: Any) -> str:
    """Return the filename stem for a local image path."""
    text = str(value).split("?", 1)[0]
    return Path(text).stem.lower()


def _get_realworldqa_sample_id(
    message: list[dict[str, Any]],
) -> int | None:
    """Extract RealWorldQA sample ID from an image filename such as 500.webp."""
    for part in message:
        if part.get("type") != "image":
            continue

        filename = Path(str(part.get("value", "")).split("?")[0]).stem
        match = re.search(r"(\d+)$", filename)
        if match:
            return int(match.group(1))

    return None


def _load_chartqa_id_map(
    data_file: str,
) -> dict[str, list[tuple[int, str]]]:
    """
    Build image-stem -> [(TSV index, normalized question), ...].

    ChartQA image names are hashes, so the TSV index cannot be extracted
    from the image filename.
    """
    import pandas as pd

    path = Path(data_file).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"ChartQA TSV not found: {path}")

    data = pd.read_csv(path, sep="\t")
    required = {"index", "image_path", "question"}
    missing = required - set(data.columns)
    if missing:
        raise RuntimeError(
            f"ChartQA TSV 缺少必要列: {sorted(missing)}; file={path}"
        )

    mapping: dict[str, list[tuple[int, str]]] = {}
    for _, row in data.iterrows():
        stem = _image_stem(row["image_path"])
        if not stem or stem == "nan":
            continue
        sample_id = int(row["index"])
        question = _normalize_text(row["question"])
        mapping.setdefault(stem, []).append((sample_id, question))

    print(
        f"[HAWK ChartQA] Loaded TSV mapping: {len(mapping)} images, "
        f"{len(data)} rows, file={path}",
        flush=True,
    )
    return mapping


def _get_chartqa_sample_id(
    message: list[dict[str, Any]],
    image_to_rows: dict[str, list[tuple[int, str]]],
) -> int | None:
    """
    Match a VLMEvalKit message to the ChartQA TSV index.

    First match by image stem and question text. If that image occurs only
    once in the TSV, use its sole row as a safe fallback.
    """
    image_stems = [
        _image_stem(part.get("value", ""))
        for part in message
        if part.get("type") == "image"
    ]
    text_parts = [
        str(part.get("value", ""))
        for part in message
        if part.get("type") == "text"
    ]
    prompt_text = _normalize_text("\n".join(text_parts))

    candidates: list[tuple[int, str]] = []
    seen_ids: set[int] = set()
    for stem in image_stems:
        for item in image_to_rows.get(stem, []):
            if item[0] not in seen_ids:
                candidates.append(item)
                seen_ids.add(item[0])

    if not candidates:
        return None

    matched = [
        sample_id
        for sample_id, question in candidates
        if question and question in prompt_text
    ]
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        raise RuntimeError(
            "ChartQA message 中匹配到多个 TSV 问题，无法唯一确定样本 ID: "
            f"{matched}"
        )

    # A single TSV row for this image is unambiguous even if VLMEvalKit
    # has wrapped or reformatted the question prompt.
    if len(candidates) == 1:
        return candidates[0][0]

    raise RuntimeError(
        "ChartQA 图片对应多个问题，但无法从 message 文本中匹配唯一问题。"
        f" image_stems={image_stems}, "
        f"candidate_ids={[x[0] for x in candidates]}, "
        f"prompt_preview={prompt_text[:300]!r}"
    )


def _load_dynamic_weights(
    prediction_path: str,
) -> dict[int, tuple[float, ...]]:
    """Load per-sample predicted Head weights from an N x 28 tensor."""
    path = Path(prediction_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Dynamic prediction file not found: {path}")

    print(f"[HAWK Dynamic] Loading predictions: {path}", flush=True)

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        data = torch.load(path, map_location="cpu")

    if not isinstance(data, dict):
        raise TypeError("预测文件必须是包含 sample_ids 和预测权重的字典")
    if "sample_ids" not in data:
        raise KeyError("预测文件缺少 sample_ids")

    # sample_ids may be a list of strings, e.g. ["2000", ..., "2499"].
    raw_ids = data["sample_ids"]
    if isinstance(raw_ids, torch.Tensor):
        raw_ids = raw_ids.reshape(-1).tolist()
    sample_ids = [int(str(x)) for x in list(raw_ids)]

    prediction_keys = (
        "predicted_weights",
        "predictions",
        "test_predictions",
        "weights",
    )
    predictions = None
    for key in prediction_keys:
        if key in data:
            try:
                candidate = torch.as_tensor(data[key], dtype=torch.float32)
            except (TypeError, ValueError):
                continue
            if candidate.ndim == 2 and candidate.shape[1] == 28:
                predictions = candidate
                break

    if predictions is None:
        for key, value in data.items():
            try:
                candidate = torch.as_tensor(value, dtype=torch.float32)
            except (TypeError, ValueError):
                continue
            if candidate.ndim == 2 and candidate.shape[1] == 28:
                predictions = candidate
                print(
                    f"[HAWK Dynamic] Found prediction tensor: {key}",
                    flush=True,
                )
                break

    if predictions is None:
        raise ValueError("预测文件中没有找到形状为 N×28 的权重张量")
    if len(sample_ids) != predictions.shape[0]:
        raise ValueError(
            f"样本数量不一致：sample_ids={len(sample_ids)}, "
            f"predictions={predictions.shape[0]}"
        )
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("预测文件中的 sample_ids 存在重复")
    if not torch.isfinite(predictions).all():
        raise ValueError("预测权重包含 NaN 或 Inf")
    if (predictions < 0).any():
        raise ValueError("预测权重包含负数")

    row_sums = predictions.sum(dim=1)
    if not torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-3,
        rtol=1e-3,
    ):
        raise ValueError("预测权重未按样本归一化（每行权重和应为 1）")

    result = {
        sample_id: tuple(float(x) for x in weights.tolist())
        for sample_id, weights in zip(sample_ids, predictions)
    }

    print(
        f"[HAWK Dynamic] Loaded {len(result)} samples, "
        f"{predictions.shape[1]} Heads; IDs={min(result)}..{max(result)}",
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
                    "outputs/head_predictor/test_predictions.pt"
                ),
                hawk_chartqa_dynamic_weights_path: str | None = (
                    "outputs/chartqa_head_predictor/test_predictions.pt"
                ),
                hawk_chartqa_data_file: str = (
                    "data/vlmeval/ChartQA_TEST_local.tsv"
                ),
                **model_kwargs: Any,
            ) -> None:

                self._hawk_keep_ratio = hawk_keep_ratio
                self._hawk_trace_path = hawk_trace_path
                self._hawk_dynamic_weights_path = hawk_dynamic_weights_path
                self._hawk_chartqa_dynamic_weights_path = (
                    hawk_chartqa_dynamic_weights_path
                )
                self._hawk_chartqa_data_file = hawk_chartqa_data_file
                self._hawk_dynamic_enabled = (
                    os.environ.get("HAWK_DISABLE_DYNAMIC_WEIGHTS", "0") != "1"
                )

                super().__init__(*model_args, **model_kwargs)

                # 每个 worker 只使用一张 GPU，将模型放到对应 GPU。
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

                # 延迟加载：只在实际运行相应数据集时加载对应预测文件。
                self._hawk_realworldqa_weights = None
                self._hawk_chartqa_weights = None
                self._hawk_chartqa_id_map = None

                if not self._hawk_dynamic_enabled:
                    print(
                        "[HAWK Dynamic] Disabled by "
                        "HAWK_DISABLE_DYNAMIC_WEIGHTS=1; using configured "
                        "static head weights.",
                        flush=True,
                    )

            def _get_realworldqa_weights(self):
                if self._hawk_realworldqa_weights is None:
                    if not self._hawk_dynamic_weights_path:
                        raise RuntimeError(
                            "RealWorldQA dynamic weights path is not configured"
                        )
                    self._hawk_realworldqa_weights = _load_dynamic_weights(
                        self._hawk_dynamic_weights_path
                    )
                return self._hawk_realworldqa_weights

            def _get_chartqa_weights(self):
                if self._hawk_chartqa_weights is None:
                    if not self._hawk_chartqa_dynamic_weights_path:
                        raise RuntimeError(
                            "ChartQA dynamic weights path is not configured"
                        )
                    self._hawk_chartqa_weights = _load_dynamic_weights(
                        self._hawk_chartqa_dynamic_weights_path
                    )
                return self._hawk_chartqa_weights

            def _get_chartqa_id_map(self):
                if self._hawk_chartqa_id_map is None:
                    self._hawk_chartqa_id_map = _load_chartqa_id_map(
                        self._hawk_chartqa_data_file
                    )
                return self._hawk_chartqa_id_map

            def _restore_original_prompt_for_vlmeval(
                self,
                original_generate: Any,
                *generate_args: Any,
                **generate_kwargs: Any,
            ) -> torch.Tensor:

                generated = original_generate(
                    *generate_args,
                    **generate_kwargs,
                )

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
                    [
                        input_ids.to(generated.device),
                        generated_only,
                    ],
                    dim=1,
                )

            def generate_inner_transformers(
                self,
                message: list[dict[str, Any]],
                dataset: str | None = None,
            ) -> str:

                original_generate = self.model.generate

                # integration.py 将配置保存在 self.model.model 上。
                hawk_model = self.model.model
                original_config = hawk_model._hawk_config

                dataset_name = str(dataset or "").lower()
                sample_id = None
                dynamic_weights = None

                if self._hawk_dynamic_enabled:
                    if "realworldqa" in dataset_name:
                        sample_id = _get_realworldqa_sample_id(message)
                        if sample_id is None:
                            raise RuntimeError(
                                "无法从图片路径识别 RealWorldQA 样本编号"
                            )
                        dynamic_weights = self._get_realworldqa_weights().get(
                            sample_id
                        )
                        if dynamic_weights is None:
                            raise RuntimeError(
                                f"RealWorldQA 预测文件中找不到样本 "
                                f"{sample_id} 的动态权重"
                            )

                    elif "chartqa" in dataset_name:
                        sample_id = _get_chartqa_sample_id(
                            message,
                            self._get_chartqa_id_map(),
                        )
                        if sample_id is None:
                            raise RuntimeError(
                                "无法根据图片路径在 ChartQA TSV 中识别样本"
                            )
                        dynamic_weights = self._get_chartqa_weights().get(
                            sample_id
                        )
                        if dynamic_weights is None:
                            raise RuntimeError(
                                f"ChartQA 预测文件中找不到样本 {sample_id} "
                                "的动态权重。当前预测文件应覆盖测试 index "
                                "2000～2499。"
                            )

                response = None
                try:
                    if dynamic_weights is not None:
                        # 为当前样本临时设置自己的 28 维动态权重。
                        hawk_model._hawk_config = replace(
                            original_config,
                            head_weights=dynamic_weights,
                        )
                        print(
                            f"[HAWK Dynamic] dataset={dataset}, "
                            f"sample_id={sample_id}, "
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
                    # 恢复 generate 函数和原始 HAWK 配置。
                    self.model.generate = original_generate
                    hawk_model._hawk_config = original_config

                self._write_hawk_trace(
                    message,
                    dataset,
                    response,
                    sample_id,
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

                text = "\n".join(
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
                        text.encode()
                    ).hexdigest(),
                    "images": images,
                    "response": response,
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                    "pruning": get_last_pruning_stats(self.model),
                }
                with trace_path.open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

        return _ConfiguredHawkQwen2VLChat(*args, **kwargs)


class HawkLocalImageMCQDataset:
    """Factory for an ImageMCQDataset backed by a prepared local TSV file."""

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

        from vlmeval.dataset.image_mcq import ImageMCQDataset
        from vlmeval.smp import load

        class _LocalImageMCQDataset(ImageMCQDataset):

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

                # RealWorldQA 只使用测试集 index 500～764。
                if str(dataset).lower() == "realworldqa":
                    if "index" not in data.columns:
                        raise RuntimeError(
                            "RealWorldQA TSV 缺少 index 列"
                        )

                    data = data[
                        data["index"].astype(int) >= 500
                    ].copy()
                    data = data.reset_index(drop=True)

                    if data.empty:
                        raise RuntimeError(
                            "RealWorldQA 测试集筛选结果为空，请检查 TSV 文件。"
                        )

                    print(
                        f"[HAWK Dynamic] RealWorldQA test split: "
                        f"{len(data)} samples, "
                        f"index={data['index'].min()}~"
                        f"{data['index'].max()}",
                        flush=True,
                    )
                return data

        return _LocalImageMCQDataset()


class HawkLocalImageVQADataset:
    """Factory for an ImageVQADataset backed by a prepared local TSV file."""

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

        class _LocalImageVQADataset(ImageVQADataset):

            def __init__(self) -> None:
                self._hawk_data_file = str(
                    Path(data_file).expanduser().resolve()
                )
                self._hawk_dataset_name = str(dataset)
                super().__init__(
                    dataset=dataset,
                    skip_noimg=skip_noimg,
                )

            def load_data(self, dataset_name: str) -> Any:
                del dataset_name
                self.data_path = self._hawk_data_file
                data = load(self._hawk_data_file)

                # ChartQA_TEST 只使用测试集 index 2000～2499。
                # 保留原始 index 列，用于匹配 test_predictions.pt 中的 sample_ids。
                if "chartqa" in self._hawk_dataset_name.lower():
                    if "index" not in data.columns:
                        raise RuntimeError(
                            "ChartQA TSV 缺少 index 列，无法筛选测试集。"
                        )

                    data["index"] = data["index"].astype(int)
                    original_count = len(data)

                    data = data[data["index"] >= 2000].copy()
                    data = data.reset_index(drop=True)

                    if data.empty:
                        raise RuntimeError(
                            "ChartQA 测试集筛选结果为空，请检查 TSV 文件。"
                        )

                    actual_min = int(data["index"].min())
                    actual_max = int(data["index"].max())
                    if actual_min != 2000 or actual_max != 2499:
                        raise RuntimeError(
                            "ChartQA 测试集 index 范围异常："
                            f"{actual_min}～{actual_max}，"
                            "预期为 2000～2499。"
                        )

                    if len(data) != 500:
                        raise RuntimeError(
                            "ChartQA 测试集数量异常："
                            f"实际 {len(data)} 条，预期 500 条。"
                        )

                    print(
                        "[HAWK ChartQA] Test split loaded: "
                        f"{len(data)} samples, "
                        f"original rows={original_count}, "
                        f"index={actual_min}～{actual_max}",
                        flush=True,
                    )

                return data

        return _LocalImageVQADataset()


class HawkLocalImageYORNDataset:
    """Factory for an ImageYORNDataset backed by a prepared local TSV file."""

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

        from vlmeval.dataset.image_yorn import ImageYORNDataset
        from vlmeval.smp import load

        class _LocalImageYORNDataset(ImageYORNDataset):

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
                return load(self._hawk_data_file)

        return _LocalImageYORNDataset()
