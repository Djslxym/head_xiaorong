
import os
import json
import argparse
import traceback
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate sample-wise visual QK attention-head ablation labels."
    )
    parser.add_argument(
        "--model_path", type=str,
        default="models/Qwen2.5-VL-7B-Instruct"
    )
    parser.add_argument(
        "--data_path", type=str,
        default="data/vlmeval/RealWorldQA_local.tsv"
    )
    parser.add_argument(
        "--image_root", type=str,
        default="data/vlmeval/images/RealWorldQA"
    )
    parser.add_argument(
        "--output", type=str,
        default="outputs/head_labels/visual_ablation_layer0.jsonl"
    )
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Maximum number of samples. 0 means all samples."
    )
    parser.add_argument(
        "--gpus", type=str, default="0",
        help="One physical GPU ID, e.g. 7"
    )
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument(
        "--question_column", type=str, default="question"
    )
    parser.add_argument(
        "--answer_column", type=str, default="answer"
    )
    parser.add_argument(
        "--image_column", type=str, default="image_path"
    )
    parser.add_argument(
        "--id_column", type=str, default="index"
    )
    parser.add_argument(
        "--option_columns", type=str, default="A,B,C,D",
        help="Optional choice columns, comma-separated. Empty string disables options."
    )
    return parser.parse_args()


def configure_gpus(gpu_ids):
    gpu_ids = str(gpu_ids).strip()
    if not gpu_ids:
        raise ValueError("--gpus cannot be empty.")

    gpu_list = [x.strip() for x in gpu_ids.split(",") if x.strip()]
    if len(gpu_list) != 1:
        raise ValueError(
            "This script currently supports one GPU only. "
            "Specify one GPU, e.g. --gpus 7."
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
        raise RuntimeError("CUDA is not available or no visible CUDA GPU.")

    print("GPU:", torch.cuda.get_device_name(0))

    free_memory, total_memory = torch.cuda.mem_get_info(0)
    print("GPU free memory:", round(free_memory / 1024**3, 2), "GB")
    print("GPU total memory:", round(total_memory / 1024**3, 2), "GB")

    if free_memory < 12 * 1024**3:
        print("[Warning] Available GPU memory is below 12 GB.")

    print("\nLoading processor...")
    processor = AutoProcessor.from_pretrained(model_path)

    print("\nLoading model on CPU first...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )

    model.eval()
    print("Model loaded on CPU.")
    print("Model dtype:", next(model.parameters()).dtype)

    print("\nMoving entire model to cuda:0...")
    model = model.to(torch.device("cuda:0"))
    torch.cuda.synchronize()

    embedding_device = model.get_input_embeddings().weight.device
    parameter_devices = sorted(
        set(str(p.device) for p in model.parameters())
    )
    lm_head_device = model.lm_head.weight.device

    print("\n========== Actual Model Device Check ==========")
    print("Input embedding device:", embedding_device)
    print("Model parameter devices:", parameter_devices)
    print("LM head device:", lm_head_device)

    if embedding_device.type != "cuda":
        raise RuntimeError(
            f"Model embedding is on {embedding_device}, not CUDA."
        )

    if parameter_devices != ["cuda:0"]:
        raise RuntimeError(
            f"Model parameters are not all on cuda:0: {parameter_devices}"
        )

    if lm_head_device.type != "cuda":
        raise RuntimeError(
            f"LM head is not on CUDA: {lm_head_device}"
        )

    allocated = torch.cuda.memory_allocated(0)
    reserved = torch.cuda.memory_reserved(0)

    print("\n========== GPU Memory After Loading ==========")
    print("GPU 0 allocated:", round(allocated / 1024**3, 2), "GB")
    print("GPU 0 reserved:", round(reserved / 1024**3, 2), "GB")

    if allocated < 10 * 1024**3:
        raise RuntimeError(
            "GPU memory allocation is unexpectedly low. "
            "Check whether the model is fully loaded."
        )

    print("\nGPU loading verification PASSED.")

    return model, processor


def _clean_cell(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def build_messages(row, image_path, option_columns):
    question = _clean_cell(row["question"])

    option_lines = []
    for option in option_columns:
        if option in row.index:
            value = _clean_cell(row[option])
            if value:
                option_lines.append(f"{option}. {value}")

    if option_lines:
        question_text = (
            f"Question: {question}\n"
            f"Options:\n"
            + "\n".join(option_lines)
            + "\nPlease answer the question using the provided options."
        )
    else:
        question_text = (
            f"Question: {question}\n"
            "Please answer the question based on the image. "
            "Give a concise answer."
        )

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": question_text},
        ],
    }]

    return messages


def prepare_model_inputs(messages, answer, processor, model):
    import torch
    from qwen_vl_utils import process_vision_info

    image_inputs, video_inputs = process_vision_info(messages)

    prefix_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    full_messages = messages + [
        {"role": "assistant", "content": answer}
    ]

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
    prefix_len = int(prefix_ids.shape[1])

    if full_ids.shape[1] <= prefix_len:
        raise RuntimeError(
            "Full input is not longer than prefix input; "
            "answer tokens cannot be located."
        )

    if not torch.equal(prefix_ids[0], full_ids[0, :prefix_len]):
        raise RuntimeError(
            "Prefix token IDs do not match the beginning of full input. "
            "Cannot safely determine answer token positions."
        )

    answer_token_ids = processor.tokenizer(
        answer,
        add_special_tokens=False,
    )["input_ids"]

    if not answer_token_ids:
        raise RuntimeError(
            f"Answer {answer!r} produces zero tokens."
        )

    answer_len = len(answer_token_ids)
    answer_start = prefix_len
    answer_end = answer_start + answer_len

    if answer_end > full_ids.shape[1]:
        raise RuntimeError(
            "Answer token span exceeds the full input sequence."
        )

    actual_answer_ids = full_ids[
        0, answer_start:answer_end
    ].tolist()

    if actual_answer_ids != answer_token_ids:
        raise RuntimeError(
            "Answer token verification failed. The answer tokenization "
            "in context differs from standalone tokenization. "
            f"Standalone={answer_token_ids}; "
            f"in_context={actual_answer_ids}. "
            "Check answer whitespace or chat-template boundary."
        )

    input_device = model.get_input_embeddings().weight.device

    model_inputs = {}
    for key, value in full_inputs.items():
        model_inputs[key] = (
            value.to(input_device)
            if torch.is_tensor(value)
            else value
        )

    return model_inputs, answer_start, answer_token_ids


def calculate_answer_loss(
    model,
    model_inputs,
    answer_position,
    answer_token_ids,
    state,
):
    import torch
    import torch.nn.functional as F

    answer_len = len(answer_token_ids)

    with torch.inference_mode():
        state["target_layer_active"] = False
        calls_before = state.get("intercepted_calls", 0)

        try:
            outputs = model(**model_inputs)

            if (
                state.get("head") is not None
                and state.get("intercepted_calls", 0) == calls_before
            ):
                raise RuntimeError(
                    "Visual QK ablation hook did not intercept SDPA "
                    "in the selected layer."
                )

        finally:
            state["target_layer_active"] = False

        logits = outputs.logits[
            0,
            answer_position - 1:
            answer_position + answer_len - 1,
            :
        ].float()

        targets = torch.tensor(
            answer_token_ids,
            dtype=torch.long,
            device=logits.device,
        )

        if logits.shape[0] != answer_len:
            raise RuntimeError(
                f"Logit/target length mismatch: "
                f"logits={logits.shape[0]}, targets={answer_len}"
            )

        sum_nll = F.cross_entropy(
            logits,
            targets,
            reduction="sum",
        )

        sum_nll_value = float(sum_nll.item())

        del outputs, logits, targets, sum_nll

    return sum_nll_value


def install_visual_head_ablation(model, layer_index):
    """
    Simultaneously ablate visual Q and visual K for one query head.

    K ablation:
        Mask visual-key columns before Softmax.

    Q ablation:
        Zero the selected head's attention outputs at visual-query rows.

    Text positions and other heads remain unchanged.
    """
    import torch
    import torch.nn.functional as F

    layers = model.model.language_model.layers

    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(
            f"Invalid layer index: {layer_index}. "
            f"Model has {len(layers)} layers."
        )

    attention = layers[layer_index].self_attn

    num_heads = attention.num_heads
    head_dim = attention.head_dim
    num_kv_heads = attention.num_key_value_heads

    print("\n========== Visual QK Attention Ablation Structure ==========")
    print("Layer:", layer_index)
    print("Query Heads:", num_heads)
    print("KV Heads:", num_kv_heads)
    print("Head Dimension:", head_dim)
    print(
        "Attention implementation:",
        getattr(model.config, "_attn_implementation", "unknown"),
    )

    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError(
            "This implementation requires attn_implementation='sdpa'."
        )

    state = {
        "head": None,
        "visual_mask": None,
        "visual_token_count": 0,
        "target_layer_active": False,
        "intercepted_calls": 0,
    }

    original_sdpa = F.scaled_dot_product_attention

    def patched_sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        head_index = state["head"]
        visual_mask = state["visual_mask"]

        if (
            not state["target_layer_active"]
            or head_index is None
            or visual_mask is None
        ):
            return original_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )

        if query.ndim != 4:
            raise RuntimeError(
                f"Expected SDPA query shape [B,H,Q,D], "
                f"got {tuple(query.shape)}"
            )

        batch_size, query_heads, query_len, _ = query.shape
        key_len = key.shape[-2]

        if not (0 <= int(head_index) < query_heads):
            raise RuntimeError(
                f"Invalid head index {head_index} "
                f"for {query_heads} query heads."
            )

        if visual_mask.shape != (batch_size, key_len):
            raise RuntimeError(
                "Visual mask/key length mismatch: "
                f"mask={tuple(visual_mask.shape)}, key_len={key_len}"
            )

        if query_len != key_len:
            raise RuntimeError(
                "Visual QK ablation requires aligned full-sequence "
                f"positions: query_len={query_len}, key_len={key_len}."
            )

        if visual_mask.shape != (batch_size, query_len):
            raise RuntimeError(
                "Visual mask/query length mismatch: "
                f"mask={tuple(visual_mask.shape)}, query_len={query_len}"
            )

        # Convert the existing mask to additive [B,H,Q,K].
        if attn_mask is None:
            base_mask = torch.zeros(
                (batch_size, query_heads, query_len, key_len),
                dtype=query.dtype,
                device=query.device,
            )
        else:
            mask = attn_mask.to(device=query.device)

            if mask.dtype == torch.bool:
                base_mask = torch.zeros(
                    mask.shape,
                    dtype=query.dtype,
                    device=query.device,
                )
                base_mask = base_mask.masked_fill(
                    ~mask,
                    float("-inf"),
                )
            else:
                base_mask = mask.to(dtype=query.dtype)

            if base_mask.ndim == 2:
                base_mask = base_mask[None, None, :, :]
            elif base_mask.ndim == 3:
                base_mask = base_mask[:, None, :, :]

            try:
                base_mask = base_mask.expand(
                    batch_size,
                    query_heads,
                    query_len,
                    key_len,
                ).clone()
            except RuntimeError as exc:
                raise RuntimeError(
                    "Cannot broadcast attention mask to "
                    f"[{batch_size},{query_heads},{query_len},{key_len}]. "
                    f"Original mask shape: {tuple(attn_mask.shape)}"
                ) from exc

        # Materialize causal masking.
        if is_causal:
            causal = torch.ones(
                (query_len, key_len),
                dtype=torch.bool,
                device=query.device,
            ).tril(diagonal=key_len - query_len)

            base_mask = base_mask.masked_fill(
                ~causal[None, None, :, :],
                float("-inf"),
            )

            is_causal = False

        visual_mask = visual_mask.to(
            device=query.device,
            dtype=torch.bool,
        )

        modified_mask = base_mask.clone()

        # K ablation: block visual Key columns.
        modified_mask[:, head_index, :, :] = (
            modified_mask[:, head_index, :, :].masked_fill(
                visual_mask[:, None, :],
                float("-inf"),
            )
        )

        # Avoid fully masked rows.
        blocked_rows = (
            modified_mask[:, head_index, :, :] <= -1.0e4
        ).all(dim=-1)

        if blocked_rows.any():
            selected_rows = modified_mask[:, head_index, :, :]
            original_rows = base_mask[:, head_index, :, :]

            selected_rows[blocked_rows] = original_rows[blocked_rows]
            modified_mask[:, head_index, :, :] = selected_rows

        state["intercepted_calls"] += 1

        output = original_sdpa(
            query,
            key,
            value,
            attn_mask=modified_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=scale,
            enable_gqa=enable_gqa,
        )

        # Q ablation: zero visual Query rows for the selected head.
        # Fully blocked rows are also zeroed to avoid restoring their
        # original attention output.
        zero_rows = visual_mask | blocked_rows

        if zero_rows.any():
            output = output.clone()
            output[:, head_index, :, :] = (
                output[:, head_index, :, :].masked_fill(
                    zero_rows[:, :, None],
                    0,
                )
            )

        return output

    def target_layer_pre_hook(module, inputs):
        state["target_layer_active"] = True

    def target_layer_forward_hook(module, inputs, output):
        state["target_layer_active"] = False
        return output

    F.scaled_dot_product_attention = patched_sdpa

    pre_handle = attention.register_forward_pre_hook(
        target_layer_pre_hook
    )

    post_handle = attention.register_forward_hook(
        target_layer_forward_hook
    )

    print("Visual QK attention ablation hook installed.")
    print("K ablation: visual Key columns masked before Softmax.")
    print("Q ablation: visual Query rows zeroed after SDPA.")

    return (
        state,
        (pre_handle, post_handle),
        original_sdpa,
        num_heads,
        head_dim,
    )


def build_visual_token_mask(model, model_inputs):
    import torch

    if "input_ids" not in model_inputs:
        raise RuntimeError(
            "model_inputs has no input_ids; cannot locate visual tokens."
        )

    input_ids = model_inputs["input_ids"]
    config = model.config

    candidate_ids = []

    for attr in ("image_token_id", "video_token_id"):
        token_id = getattr(config, attr, None)

        if token_id is not None:
            candidate_ids.append(int(token_id))

    if not candidate_ids:
        candidate_ids = [151655, 151656]

    visual_mask = torch.zeros_like(
        input_ids,
        dtype=torch.bool,
    )

    for token_id in candidate_ids:
        visual_mask |= input_ids.eq(token_id)

    count = int(visual_mask.sum().item())

    if count == 0:
        raise RuntimeError(
            "No image/video placeholder tokens were found in input_ids. "
            "Check processor expansion and config token IDs."
        )

    return visual_mask, count


def calculate_sample_losses(
    model,
    model_inputs,
    answer_position,
    answer_token_ids,
    state,
    num_heads,
):
    import math

    visual_mask, visual_count = build_visual_token_mask(
        model,
        model_inputs,
    )

    state["visual_mask"] = visual_mask
    state["visual_token_count"] = visual_count

    print("Visual placeholder token count:", visual_count)

    state["head"] = None

    print()
    print("Calculating baseline SUM NLL...")

    baseline_sum_nll = calculate_answer_loss(
        model,
        model_inputs,
        answer_position,
        answer_token_ids,
        state,
    )

    print(f"Baseline SUM NLL: {baseline_sum_nll:.8f}")

    baseline_probability = math.exp(-baseline_sum_nll)
    print(
        f"Baseline Answer Probability: "
        f"{baseline_probability:.12f}"
    )

    head_sum_nlls = []

    print()
    print("========== Head SUM NLL Changes ==========")

    for head_index in range(num_heads):
        state["head"] = head_index

        sum_nll_value = calculate_answer_loss(
            model,
            model_inputs,
            answer_position,
            answer_token_ids,
            state,
        )

        head_sum_nlls.append(sum_nll_value)

        delta = sum_nll_value - baseline_sum_nll

        ablated_probability = math.exp(-sum_nll_value)
        probability_change = (
            baseline_probability - ablated_probability
        )

        if delta > 0:
            change_type = "SUM NLL Increased"
        elif delta < 0:
            change_type = "SUM NLL Decreased"
        else:
            change_type = "No Change"

        print(
            f"Head {head_index:02d} | "
            f"Ablated SUM NLL: {sum_nll_value:.8f} | "
            f"{change_type}: {abs(delta):.8f}"
        )

        print(
            f"           Baseline Probability: "
            f"{baseline_probability:.12f}"
        )
        print(
            f"           Ablation Probability: "
            f"{ablated_probability:.12f}"
        )

        probability_change_percent = probability_change * 100.0

        print(
            f"           Probability Change "
            f"(Baseline - Ablation): "
            f"{probability_change_percent:+.6f}%"
        )

    state["head"] = None
    state["target_layer_active"] = False

    return (
        baseline_sum_nll,
        head_sum_nlls,
        visual_count,
    )


def generate_labels(
    baseline_sum_nll,
    head_sum_nlls,
    eps,
):
    import math

    baseline_probability = math.exp(-baseline_sum_nll)

    head_probabilities = [
        math.exp(-sum_nll)
        for sum_nll in head_sum_nlls
    ]

    delta_sum_probabilities = [
        baseline_probability - probability
        for probability in head_probabilities
    ]

    target_weights = [
        max(0.0, delta)
        for delta in delta_sum_probabilities
    ]

    weight_sum = sum(target_weights)

    if weight_sum <= eps:
        normalized_target_weights = [0.0] * len(target_weights)
        valid = False
    else:
        normalized_target_weights = [
            weight / weight_sum
            for weight in target_weights
        ]
        valid = True

    return (
        baseline_probability,
        head_probabilities,
        delta_sum_probabilities,
        target_weights,
        normalized_target_weights,
        valid,
    )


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
        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        f.flush()


def resolve_image_path(image_name, image_root):
    image_path = Path(image_name)

    if not image_path.is_absolute():
        image_path = Path(image_root) / image_path

    if image_path.exists():
        return image_path

    fallback_path = (
        Path(image_root) / Path(image_name).name
    )

    if fallback_path.exists():
        return fallback_path

    raise FileNotFoundError(
        f"Image not found: {image_path} "
        f"(fallback also missing: {fallback_path})"
    )


def print_nll_summary(
    baseline_sum_nll,
    delta_sum_nlls,
):
    increased_heads = sum(
        1 for x in delta_sum_nlls if x > 0
    )

    decreased_heads = sum(
        1 for x in delta_sum_nlls if x < 0
    )

    unchanged_heads = sum(
        1 for x in delta_sum_nlls if x == 0
    )

    print()
    print("========== SUM NLL Change Summary ==========")
    print("Baseline SUM NLL:", f"{baseline_sum_nll:.8f}")
    print("SUM NLL increased heads:", increased_heads)
    print("SUM NLL decreased heads:", decreased_heads)
    print("Unchanged heads:", unchanged_heads)

    print()
    print("SUM NLL increases:")

    for i, delta in enumerate(delta_sum_nlls):
        if delta > 0:
            print(
                f"Head {i:02d}: "
                f"Increase = {delta:.8f}"
            )

    print()
    print("SUM NLL decreases:")

    for i, delta in enumerate(delta_sum_nlls):
        if delta < 0:
            print(
                f"Head {i:02d}: "
                f"Decrease = {-delta:.8f}"
            )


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
    print("Device: cuda:0")
    print("Output:", args.output)

    if not os.path.isfile(args.data_path):
        raise FileNotFoundError(args.data_path)

    os.makedirs(
        os.path.dirname(args.output) or ".",
        exist_ok=True,
    )

    df = pd.read_csv(
        args.data_path,
        sep="\t",
    )

    required_columns = [
        args.answer_column,
        args.question_column,
        args.image_column,
    ]

    for column in required_columns:
        if column not in df.columns:
            raise RuntimeError(
                f"Missing required dataset column: {column}"
            )

    df = df.copy()

    df["__answer"] = df[args.answer_column]
    df["__question"] = df[args.question_column]
    df["__image_path"] = df[args.image_column]

    if args.id_column in df.columns:
        df["__sample_id"] = df[args.id_column].astype(str)
    else:
        df["__sample_id"] = [
            str(i) for i in range(len(df))
        ]

    option_columns = [
        x.strip()
        for x in args.option_columns.split(",")
        if x.strip()
    ]

    option_columns = [
        x for x in option_columns
        if x in df.columns
    ]

    if args.limit > 0:
        df = df.head(args.limit)

    print("\n========== Dataset ==========")
    print("Samples to scan:", len(df))
    print("Question column:", args.question_column)
    print("Answer column:", args.answer_column)
    print("Image column:", args.image_column)
    print(
        "Available option columns:",
        option_columns or "None (open-ended VQA)",
    )
    print(
        "Answer scoring: sum NLL over all answer content tokens"
    )
    print("Ablation: visual Q and visual K")

    model, processor = load_model(args.model_path)

    (
        state,
        hook_handles,
        original_sdpa,
        num_heads,
        head_dim,
    ) = install_visual_head_ablation(
        model,
        args.layer,
    )

    processed_ids = load_processed_ids(args.output)

    print("\nAlready processed:", len(processed_ids))

    success_count = 0
    invalid_count = 0
    error_count = 0
    skipped_count = 0

    try:
        for position, (_, row) in enumerate(df.iterrows()):

            sample_id = str(row["__sample_id"])

            if sample_id in processed_ids:
                skipped_count += 1
                continue

            answer = _clean_cell(row["__answer"])
            question = _clean_cell(row["__question"])
            image_name = _clean_cell(row["__image_path"])

            if not answer:
                error_count += 1

                print(
                    f"\n[Error] Sample {sample_id}: "
                    "empty ground-truth answer."
                )

                append_jsonl(
                    args.output,
                    {
                        "sample_id": sample_id,
                        "answer": answer,
                        "status": "error",
                        "error": "Empty ground-truth answer",
                    },
                )

                continue

            try:
                image_path = resolve_image_path(
                    image_name,
                    args.image_root,
                )

                print("\n" + "=" * 65)
                print(
                    f"Sample {sample_id} "
                    f"({position + 1}/{len(df)})"
                )
                print("Question:", question)
                print("Ground Truth:", answer)
                print("Image:", image_path)

                prompt_row = row.copy()
                prompt_row["question"] = question

                messages = build_messages(
                    prompt_row,
                    image_path,
                    option_columns,
                )

                model_inputs, answer_position, answer_token_ids = (
                    prepare_model_inputs(
                        messages,
                        answer,
                        processor,
                        model,
                    )
                )

                (
                    baseline_sum_nll,
                    head_sum_nlls,
                    visual_token_count,
                ) = calculate_sample_losses(
                    model,
                    model_inputs,
                    answer_position,
                    answer_token_ids,
                    state,
                    num_heads,
                )

                (
                    baseline_probability,
                    head_probabilities,
                    delta_sum_probabilities,
                    target_weights,
                    normalized_target_weights,
                    valid,
                ) = generate_labels(
                    baseline_sum_nll,
                    head_sum_nlls,
                    args.eps,
                )

                record = {
                    "sample_id": sample_id,
                    "question": question,
                    "answer": answer,
                    "image_path": str(image_path),
                    "layer": args.layer,
                    "num_heads": num_heads,
                    "head_dim": head_dim,
                    "answer_token_count": len(answer_token_ids),
                    "answer_token_ids": answer_token_ids,
                    "label_type": "sum_answer_probability_drop",
                    "ablation_method": (
                        "mask_visual_query_and_key"
                    ),
                    "visual_token_count": visual_token_count,
                    "baseline_sum_nll": baseline_sum_nll,
                    "head_sum_nlls": head_sum_nlls,
                    "baseline_probability": baseline_probability,
                    "head_probabilities": head_probabilities,
                    "delta_sum_probabilities": delta_sum_probabilities,
                    "target_weights": target_weights,
                    "normalized_target_weights": normalized_target_weights,
                    "valid": valid,
                    "status": "success",
                }

                append_jsonl(
                    args.output,
                    record,
                )

                success_count += 1

                if not valid:
                    invalid_count += 1

                print("\n========== Sample Result ==========")
                print(
                    "Answer token count:",
                    len(answer_token_ids),
                )
                print(
                    f"Baseline SUM NLL: "
                    f"{baseline_sum_nll:.8f}"
                )

                delta_sum_nlls = [
                    head_nll - baseline_sum_nll
                    for head_nll in head_sum_nlls
                ]

                print_nll_summary(
                    baseline_sum_nll,
                    delta_sum_nlls,
                )

                print()
                print("Valid label:", valid)
                print("Baseline probability:", baseline_probability)
                print(
                    "Head probabilities:",
                    [round(x, 8) for x in head_probabilities],
                )
                print()
                print("========== SUM Probability Changes ==========")
                print(
                    "Baseline probability:",
                    f"{baseline_probability:.12f}"
                )

                for i, delta in enumerate(delta_sum_probabilities):
                    print(
                        f"Head {i:02d}: "
                        f"Baseline - Ablation = {delta:+.12f} "
                        f"(Ablation probability: {head_probabilities[i]:.12f})"
                    )

                print(
                    "Target weights (raw probability drops):",
                    [round(x, 8) for x in target_weights],
                )
                print(
                    "Normalized target weights:",
                    [round(x, 6) for x in normalized_target_weights],
                )

                print(
                    f"Completed: {success_count} | "
                    f"Invalid: {invalid_count} | "
                    f"Errors: {error_count} | "
                    f"Skipped: {skipped_count}"
                )

                del model_inputs, messages
                torch.cuda.synchronize()

            except Exception as e:
                error_count += 1

                state["head"] = None
                state["target_layer_active"] = False

                print(
                    f"\n[Error] Sample {sample_id}: "
                    f"{type(e).__name__}: {e}"
                )

                append_jsonl(
                    args.output,
                    {
                        "sample_id": sample_id,
                        "status": "error",
                        "error": f"{type(e).__name__}: {e}",
                    },
                )

                traceback.print_exc()

    finally:
        state["head"] = None
        state["target_layer_active"] = False

        for handle in hook_handles:
            handle.remove()

        import torch.nn.functional as F
        F.scaled_dot_product_attention = original_sdpa

    print("\n" + "=" * 65)
    print("========== Finished ==========")
    print("Successful samples:", success_count)
    print("Invalid labels:", invalid_count)
    print("Errors:", error_count)
    print("Skipped existing samples:", skipped_count)
    print("Output:", args.output)


if __name__ == "__main__":
    main()
