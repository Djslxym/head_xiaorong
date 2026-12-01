#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate sample-wise attention-head importance labels for ChartQA.


Label design:
  1. Run the full Qwen2.5-VL model with teacher forcing on the ground-truth answer.
  2. Calculate mean CE over answer tokens only (not image/question/prompt tokens).
  3. Ablate one attention head at a time and recalculate answer-token CE.
  4. delta_h = max(0, CE_ablate_h - CE_baseline)
  5. Normalize positive deltas into target_weights.

The output JSONL fields preserve the RealWorldQA label script format:
sample_id, question, answer, image_path, layer, num_heads, head_dim,
baseline_loss, head_losses, deltas, target_weights, valid, status.
"""

import os
import json
import ast
import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate sample-wise attention-head importance labels for ChartQA."
    )
    parser.add_argument(
        "--model_path", type=str,
        default="models/Qwen2.5-VL-7B-Instruct"
    )
    parser.add_argument(
        "--data_path", type=str,
        default="data/vlmeval/ChartQA_TEST_local.tsv"
    )
    parser.add_argument(
        "--image_root", type=str,
        default="data/vlmeval/images/ChartQA_TEST"
    )
    parser.add_argument(
        "--output", type=str,
        default="outputs/head_labels/chartqa_layer0.jsonl"
    )
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Maximum number of samples. 0 means all samples."
    )
    parser.add_argument(
        "--gpus", type=str, default="0",
        help="One physical GPU ID, e.g. 2."
    )
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument(
        "--question_column", type=str, default="",
        help="Optional explicit question column name."
    )
    parser.add_argument(
        "--answer_column", type=str, default="",
        help="Optional explicit answer column name."
    )
    parser.add_argument(
        "--image_column", type=str, default="",
        help="Optional explicit image-path column name."
    )
    parser.add_argument(
        "--id_column", type=str, default="",
        help="Optional explicit sample-ID column name."
    )
    return parser.parse_args()


def configure_gpus(gpu_ids):
    gpu_ids = str(gpu_ids).strip()
    if not gpu_ids:
        raise ValueError("--gpus cannot be empty.")
    gpu_list = [x.strip() for x in gpu_ids.split(",") if x.strip()]
    if len(gpu_list) != 1:
        raise ValueError(
            "This script supports one GPU only. Specify one GPU, e.g. --gpus 2."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list[0]
    print("\n========== GPU Configuration ==========")
    print("Selected physical GPU:", gpu_list[0])
    print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
    return gpu_list[0]


def load_model(model_path):
    import torch
    from transformers import (
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor,
    )

    print("\n========== Loading Model ==========")
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Visible GPU count:", torch.cuda.device_count())

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("No visible CUDA GPU.")

    print("GPU:", torch.cuda.get_device_name(0))
    free_memory, total_memory = torch.cuda.mem_get_info(0)
    print("GPU free memory:", round(free_memory / 1024**3, 2), "GB")
    print("GPU total memory:", round(total_memory / 1024**3, 2), "GB")
    if free_memory < 12 * 1024**3:
        print("[Warning] Available GPU memory is below 12 GB.")

    processor = AutoProcessor.from_pretrained(model_path)
    print("Loading model on CPU first...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    model = model.to(torch.device("cuda:0"))
    torch.cuda.synchronize()

    embedding_device = model.get_input_embeddings().weight.device
    parameter_devices = sorted(
        set(str(p.device) for p in model.parameters())
    )
    print("Input embedding device:", embedding_device)
    print("Model parameter devices:", parameter_devices)
    print("LM head device:", model.lm_head.weight.device)

    if embedding_device.type != "cuda" or parameter_devices != ["cuda:0"]:
        raise RuntimeError(
            f"Model is not fully on cuda:0: {parameter_devices}"
        )
    if model.lm_head.weight.device.type != "cuda":
        raise RuntimeError("LM head is not on CUDA.")

    allocated = torch.cuda.memory_allocated(0)
    reserved = torch.cuda.memory_reserved(0)
    print("GPU 0 allocated:", round(allocated / 1024**3, 2), "GB")
    print("GPU 0 reserved:", round(reserved / 1024**3, 2), "GB")
    if allocated < 10 * 1024**3:
        raise RuntimeError(
            "GPU memory allocation is unexpectedly low; check model loading."
        )
    print("GPU loading verification PASSED.")
    return model, processor


def find_column(df, explicit_name, candidates, field_description):
    if explicit_name:
        if explicit_name not in df.columns:
            raise RuntimeError(
                f"Specified {field_description} column {explicit_name!r} "
                f"not found. Available columns: {list(df.columns)}"
            )
        return explicit_name

    lower_to_original = {str(c).lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_to_original:
            return lower_to_original[name.lower()]

    raise RuntimeError(
        f"Cannot identify {field_description} column. "
        f"Available columns: {list(df.columns)}. "
        f"Pass the corresponding --{field_description}_column argument."
    )


def load_dataset(data_path):
    suffix = Path(data_path).suffix.lower()
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(data_path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(data_path)
    if suffix in (".jsonl", ".jl"):
        return pd.read_json(data_path, lines=True)
    if suffix == ".json":
        return pd.read_json(data_path)
    raise ValueError(
        f"Unsupported dataset format: {suffix}. "
        "Use TSV, CSV, JSON, or JSONL."
    )


def normalize_answer(value):
    """Keep the reference answer as text; do not force numeric conversion."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""

    if isinstance(value, (list, tuple)):
        # ChartQA may store multiple references. Use the first non-empty
        # reference consistently for this single-reference CE label.
        for item in value:
            text = str(item).strip()
            if text:
                return text
        return ""

    text = str(value).strip()

    # Handle a JSON/Python-list string if the TSV stores list values as text.
    if text.startswith("[") and text.endswith("]"):
        parsed = None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None
        if isinstance(parsed, (list, tuple)):
            for item in parsed:
                item_text = str(item).strip()
                if item_text:
                    return item_text

    return text


def resolve_image_path(image_value, image_root):
    image_name = str(image_value).strip()
    if not image_name or image_name.lower() == "nan":
        raise FileNotFoundError("Empty image path in dataset row.")

    image_path = Path(image_name)
    if image_path.is_absolute() and image_path.exists():
        return image_path

    candidates = [
        Path(image_root) / image_path,
        Path(image_root) / image_path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Cannot find image {image_name!r}. Checked: "
        + ", ".join(str(p) for p in candidates)
    )


def build_messages(question, image_path):
    """ChartQA prompt: chart image + natural-language question."""
    question_text = (
        f"Question: {str(question).strip()}\n"
        "Please answer the question based on the chart."
    )
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": question_text},
        ],
    }]


def prepare_model_inputs(messages, answer, processor, model):
    """
    Build prefix and full sequences from the same image/question.

    The answer span is found from actual processor tokenization. CE is
    calculated only for the ground-truth answer tokens. The assistant
    end-of-turn token is deliberately excluded.
    """
    import torch
    from qwen_vl_utils import process_vision_info

    image_inputs, video_inputs = process_vision_info(messages)

    prefix_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    full_messages = messages + [{
        "role": "assistant",
        "content": answer,
    }]
    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    common_kwargs = {
        "images": image_inputs,
        "return_tensors": "pt",
        "padding": True,
    }
    if video_inputs is not None:
        common_kwargs["videos"] = video_inputs

    prefix_inputs = processor(
        text=[prefix_text],
        **common_kwargs,
    )
    full_inputs = processor(
        text=[full_text],
        **common_kwargs,
    )

    prefix_ids = prefix_inputs["input_ids"]
    full_ids = full_inputs["input_ids"]
    prefix_len = prefix_ids.shape[1]

    if full_ids.shape[1] <= prefix_len:
        raise RuntimeError(
            "Full sequence is not longer than prompt prefix; "
            "cannot locate answer tokens."
        )

    if not torch.equal(prefix_ids[0], full_ids[0, :prefix_len]):
        raise RuntimeError(
            "Prefix token IDs do not match the beginning of the full sequence. "
            "Cannot safely identify answer-token positions."
        )

    answer_token_ids = processor.tokenizer(
        answer,
        add_special_tokens=False,
    )["input_ids"]

    if not answer_token_ids:
        raise RuntimeError("Ground-truth answer produced zero tokens.")

    answer_end = prefix_len + len(answer_token_ids)
    if answer_end > full_ids.shape[1]:
        raise RuntimeError("Answer token span exceeds full input length.")

    actual_answer_ids = full_ids[0, prefix_len:answer_end].tolist()
    if actual_answer_ids != answer_token_ids:
        raise RuntimeError(
            "Answer-token verification failed. "
            f"Tokenizer(answer)={answer_token_ids}; "
            f"full-sequence span={actual_answer_ids}. "
            "This may be caused by chat-template token-boundary behavior."
        )

    input_device = model.get_input_embeddings().weight.device
    model_inputs = {}
    for key, value in full_inputs.items():
        if torch.is_tensor(value):
            model_inputs[key] = value.to(input_device)
        else:
            model_inputs[key] = value

    return model_inputs, prefix_len, answer_token_ids


def calculate_answer_loss(model, model_inputs, answer_start, answer_token_ids):
    """
    Mean answer-token CE under teacher forcing.

    For answer token y[t], use logits at the immediately preceding position:
      logits[:, answer_start - 1 : answer_end - 1]
    against:
      input_ids[:, answer_start : answer_end]

    No loss is calculated for image, question, prompt, or end-of-turn tokens.
    """
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        outputs = model(**model_inputs)
        answer_len = len(answer_token_ids)

        start_logit = answer_start - 1
        end_logit = start_logit + answer_len

        answer_logits = outputs.logits[
            0, start_logit:end_logit, :
        ].float()

        target = torch.tensor(
            answer_token_ids,
            dtype=torch.long,
            device=answer_logits.device,
        )

        if answer_logits.shape[0] != target.numel():
            raise RuntimeError(
                "Answer logits and target lengths do not match: "
                f"{answer_logits.shape[0]} vs {target.numel()}."
            )

        loss = F.cross_entropy(
            answer_logits,
            target,
            reduction="mean",
        )
        loss_value = float(loss.item())

        del outputs, answer_logits, target, loss

    return loss_value


def install_dynamic_head_hook(model, layer_index):
    """
    Ablate one query head by zeroing its head_dim segment immediately
    before the selected layer's o_proj. This preserves the same mechanism
    as the RealWorldQA label-generation script.
    """
    layers = model.model.language_model.layers
    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(
            f"Invalid layer {layer_index}; model has {len(layers)} layers."
        )

    attention = layers[layer_index].self_attn
    num_heads = attention.num_heads
    head_dim = attention.head_dim
    input_dim = attention.o_proj.in_features

    if input_dim != num_heads * head_dim:
        raise RuntimeError(
            "o_proj input dimension does not equal num_heads * head_dim."
        )

    print("\n========== Attention Structure ==========")
    print("Layer:", layer_index)
    print("Query Heads:", num_heads)
    print("KV Heads:", attention.num_key_value_heads)
    print("Head Dimension:", head_dim)
    print("o_proj Input:", input_dim)

    state = {"head": None}

    def dynamic_ablation_hook(module, inputs):
        head_index = state["head"]
        if head_index is None:
            return None

        hidden_states = inputs[0]
        start = head_index * head_dim
        end = start + head_dim

        modified = hidden_states.clone()
        modified[..., start:end] = 0
        return (modified,) + tuple(inputs[1:])

    hook_handle = attention.o_proj.register_forward_pre_hook(
        dynamic_ablation_hook
    )
    print("Dynamic Head Ablation Hook installed.")
    return state, hook_handle, num_heads, head_dim


def calculate_sample_losses(
    model, model_inputs, answer_start, answer_token_ids, state, num_heads
):
    state["head"] = None
    print("\nCalculating baseline answer-token CE...")
    baseline_loss = calculate_answer_loss(
        model, model_inputs, answer_start, answer_token_ids
    )
    print(f"Baseline answer CE: {baseline_loss:.6f}")

    head_losses = []
    for head_index in range(num_heads):
        state["head"] = head_index
        loss_value = calculate_answer_loss(
            model, model_inputs, answer_start, answer_token_ids
        )
        head_losses.append(loss_value)
        print(
            f"\rHead ablation: {head_index + 1}/{num_heads} "
            f"| Answer CE: {loss_value:.6f}",
            end="",
            flush=True,
        )

    print()
    state["head"] = None
    return baseline_loss, head_losses


def generate_labels(baseline_loss, head_losses, eps):
    """
    delta_h = max(0, CE_ablate_h - CE_baseline)
    target_weight_h = delta_h / sum_j(delta_j)

    If all positive deltas are approximately zero, mark the label invalid
    and return an all-zero target vector.
    """
    deltas = [
        max(0.0, float(loss) - float(baseline_loss))
        for loss in head_losses
    ]
    delta_sum = sum(deltas)

    if delta_sum <= eps:
        target_weights = [0.0] * len(deltas)
        valid = False
    else:
        target_weights = [delta / delta_sum for delta in deltas]
        valid = True

    return deltas, target_weights, valid


def load_processed_ids(output_path):
    processed_ids = set()
    if not os.path.exists(output_path):
        return processed_ids

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if record.get("status") == "success":
                    processed_ids.add(str(record["sample_id"]))
            except Exception:
                continue
    return processed_ids


def append_jsonl(output_path, record):
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def main():
    args = parse_args()
    physical_gpu = configure_gpus(args.gpus)

    import torch

    print("\n========== Arguments ==========")
    print("Model:", args.model_path)
    print("Dataset:", args.data_path)
    print("Image root:", args.image_root)
    print("Layer:", args.layer)
    print("Limit:", args.limit)
    print("Physical GPU:", physical_gpu)
    print("Output:", args.output)

    if not os.path.isfile(args.data_path):
        raise FileNotFoundError(args.data_path)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df = load_dataset(args.data_path)

    question_col = find_column(
        df, args.question_column,
        ["question", "query"], "question"
    )
    answer_col = find_column(
        df, args.answer_column,
        ["answer", "answers", "label", "ground_truth"], "answer"
    )
    image_col = find_column(
        df, args.image_column,
        ["image_path", "image", "img", "filename", "file_name"], "image"
    )

    id_col = None
    if args.id_column:
        id_col = find_column(df, args.id_column, [], "id")
    else:
        for candidate in ["index", "sample_id", "question_id", "id"]:
            matches = [c for c in df.columns if str(c).lower() == candidate]
            if matches:
                id_col = matches[0]
                break

    print("\n========== Dataset ==========")
    print("Rows:", len(df))
    print("Question column:", question_col)
    print("Answer column:", answer_col)
    print("Image column:", image_col)
    print("ID column:", id_col)
    print("All columns:", list(df.columns))

    if args.limit > 0:
        df = df.head(args.limit)

    model, processor = load_model(args.model_path)
    state, hook_handle, num_heads, head_dim = install_dynamic_head_hook(
        model, args.layer
    )

    processed_ids = load_processed_ids(args.output)
    print("\nAlready processed successful samples:", len(processed_ids))

    success_count = 0
    invalid_count = 0
    error_count = 0
    skipped_count = 0

    try:
        for position, (_, row) in enumerate(df.iterrows()):
            sample_id = str(
                row[id_col] if id_col is not None else position
            )

            if sample_id in processed_ids:
                skipped_count += 1
                continue

            question = str(row[question_col]).strip()
            answer = normalize_answer(row[answer_col])

            if not question or not answer:
                error_count += 1
                append_jsonl(args.output, {
                    "sample_id": sample_id,
                    "status": "error",
                    "error": "Empty question or ground-truth answer.",
                })
                print(f"\n[Skip] Sample {sample_id}: empty question/answer.")
                continue

            try:
                image_path = resolve_image_path(
                    row[image_col], args.image_root
                )
            except Exception as e:
                error_count += 1
                append_jsonl(args.output, {
                    "sample_id": sample_id,
                    "status": "error",
                    "error": str(e),
                })
                print(f"\n[Error] Sample {sample_id}: {e}")
                continue

            print("\n" + "=" * 70)
            print(f"Sample {sample_id} ({position + 1}/{len(df)})")
            print("Question:", question)
            print("Ground Truth:", answer)
            print("Image:", image_path)

            try:
                messages = build_messages(question, image_path)
                model_inputs, answer_start, answer_token_ids = (
                    prepare_model_inputs(
                        messages, answer, processor, model
                    )
                )

                baseline_loss, head_losses = calculate_sample_losses(
                    model,
                    model_inputs,
                    answer_start,
                    answer_token_ids,
                    state,
                    num_heads,
                )

                deltas, target_weights, valid = generate_labels(
                    baseline_loss, head_losses, args.eps
                )

                record = {
                    "sample_id": sample_id,
                    "question": question,
                    "answer": answer,
                    "image_path": str(image_path),
                    "layer": args.layer,
                    "num_heads": num_heads,
                    "head_dim": head_dim,

                    # Same core loss-label fields as RealWorldQA.
                    "baseline_loss": baseline_loss,
                    "head_losses": head_losses,
                    "deltas": deltas,
                    "target_weights": target_weights,

                    # Additional metadata for auditing answer-only CE.
                    "answer_token_count": len(answer_token_ids),
                    "answer_token_ids": answer_token_ids,
                    "loss_scope": "answer_tokens_only_mean_ce",
                    "valid": valid,
                    "status": "success",
                }
                append_jsonl(args.output, record)
                success_count += 1
                if not valid:
                    invalid_count += 1

                print("\n========== Sample Result ==========")
                print(f"Baseline answer CE: {baseline_loss:.6f}")
                print("Answer token count:", len(answer_token_ids))
                print("Valid label:", valid)
                print("Target weights:")
                print([round(x, 6) for x in target_weights])
                print(
                    f"Completed: {success_count} | Invalid: {invalid_count} "
                    f"| Errors: {error_count} | Skipped: {skipped_count}"
                )

                del model_inputs, messages
                torch.cuda.synchronize()

            except Exception as e:
                error_count += 1
                state["head"] = None
                append_jsonl(args.output, {
                    "sample_id": sample_id,
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                })
                print(
                    f"\n[Error] Sample {sample_id}: "
                    f"{type(e).__name__}: {e}"
                )
                import traceback
                traceback.print_exc()

    finally:
        state["head"] = None
        hook_handle.remove()

    print("\n" + "=" * 70)
    print("========== Finished ==========")
    print("Successful samples:", success_count)
    print("Invalid labels:", invalid_count)
    print("Errors:", error_count)
    print("Skipped existing samples:", skipped_count)
    print("Output:", args.output)


if __name__ == "__main__":
    main()
