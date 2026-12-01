#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train a 28-head importance predictor for ChartQA.

Input feature files follow the RealWorldQA trainer format:
{
    "fused_features": FloatTensor [N, D],
    "target_weights": FloatTensor [N, 28],   # training file only
    "sample_ids": list/tensor [N]
}

Test feature file:
{
    "fused_features": FloatTensor [M, D],
    "sample_ids": list/tensor [M]
}

Outputs (same overall format as the RealWorldQA trainer):
- best_model.pt
- training_log.json
- test_predictions.pt
"""


import os
import json
import random
import argparse
from pathlib import Path
from copy import deepcopy

# ============================================================
# 1. Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an MLP to predict 28 ChartQA attention-head importance weights."
    )

    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument(
        "--train_features",
        type=str,
        default="outputs/chartqa_vlm_features/train_features.pt",
    )
    parser.add_argument(
        "--test_features",
        type=str,
        default="outputs/chartqa_vlm_features/test_features.pt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/chartqa_head_predictor",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


args = parse_args()

# Must set GPU visibility before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 3. MLP: same architecture as the RealWorldQA trainer
# ============================================================

class HeadImportancePredictor(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden1=1024,
        hidden2=512,
        output_dim=28,
        dropout=0.2,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden2, output_dim),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 4. Data loading and verification
# ============================================================

def _normalize_ids(ids, name):
    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().tolist()
    elif hasattr(ids, "tolist") and not isinstance(ids, list):
        ids = ids.tolist()

    ids = [str(x) for x in ids]

    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} 中存在重复 sample_id。")

    return ids


def _safe_torch_load(path):
    # Feature files should contain tensors and basic Python containers only.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(path, map_location="cpu")


def load_data():
    train_path = Path(args.train_features)
    test_path = Path(args.test_features)

    if not train_path.is_file():
        raise FileNotFoundError(f"ChartQA 训练特征不存在：{train_path}")
    if not test_path.is_file():
        raise FileNotFoundError(f"ChartQA 测试特征不存在：{test_path}")

    print("\n========== Loading ChartQA Feature Files ==========")

    train_data = _safe_torch_load(train_path)
    test_data = _safe_torch_load(test_path)

    required_train = {"fused_features", "target_weights", "sample_ids"}
    required_test = {"fused_features", "sample_ids"}

    missing_train = required_train - set(train_data.keys())
    missing_test = required_test - set(test_data.keys())

    if missing_train:
        raise KeyError(f"训练特征文件缺少字段：{sorted(missing_train)}")
    if missing_test:
        raise KeyError(f"测试特征文件缺少字段：{sorted(missing_test)}")

    train_x = train_data["fused_features"].float()
    train_y = train_data["target_weights"].float()
    test_x = test_data["fused_features"].float()

    train_ids = _normalize_ids(train_data["sample_ids"], "train sample_ids")
    test_ids = _normalize_ids(test_data["sample_ids"], "test sample_ids")

    print("Train features:", tuple(train_x.shape))
    print("Train labels:", tuple(train_y.shape))
    print("Test features:", tuple(test_x.shape))
    print("Train samples:", len(train_ids))
    print("Test samples:", len(test_ids))

    if train_x.ndim != 2 or test_x.ndim != 2:
        raise ValueError("fused_features 必须是二维张量 [样本数, 特征维度]。")
    if train_y.ndim != 2:
        raise ValueError("target_weights 必须是二维张量 [样本数, 28]。")
    if train_x.shape[0] != train_y.shape[0]:
        raise ValueError("训练特征数量与训练标签数量不一致。")
    if test_x.shape[1] != train_x.shape[1]:
        raise ValueError(
            f"训练/测试特征维度不一致：{train_x.shape[1]} vs {test_x.shape[1]}"
        )
    if train_x.shape[0] != len(train_ids) or test_x.shape[0] != len(test_ids):
        raise ValueError("特征张量样本数与 sample_ids 数量不一致。")
    if train_y.shape[1] != 28:
        raise ValueError(f"标签维度应为 28，实际为 {train_y.shape[1]}。")
    if set(train_ids).intersection(test_ids):
        overlap = sorted(set(train_ids).intersection(test_ids))[:10]
        raise ValueError(f"训练集和测试集 sample_id 重叠，例如：{overlap}")

    if not torch.isfinite(train_x).all():
        raise ValueError("训练特征包含 NaN 或 Inf。")
    if not torch.isfinite(test_x).all():
        raise ValueError("测试特征包含 NaN 或 Inf。")
    if not torch.isfinite(train_y).all():
        raise ValueError("训练标签包含 NaN 或 Inf。")
    if (train_y < 0).any():
        raise ValueError("target_weights 必须为非负数。")

    # Normalize each target row to a probability distribution.
    target_sums = train_y.sum(dim=1, keepdim=True)
    if (target_sums <= 0).any():
        bad_rows = torch.where(target_sums.squeeze(1) <= 0)[0][:10].tolist()
        raise ValueError(f"发现权重和为 0 的标签行，行号示例：{bad_rows}")

    train_y = train_y / target_sums

    print("\nChartQA data verification PASSED.")

    # Normalize features using training statistics only.
    # Test-set statistics are never used.
    feature_mean = train_x.mean(dim=0, keepdim=True)
    feature_std = train_x.std(dim=0, unbiased=False, keepdim=True)
    feature_std = feature_std.clamp(min=1e-6)

    train_x = (train_x - feature_mean) / feature_std
    test_x = (test_x - feature_mean) / feature_std

    train_x = torch.nan_to_num(train_x)
    test_x = torch.nan_to_num(test_x)

    print("Feature normalization completed.")

    return (
        train_x,
        train_y,
        test_x,
        train_ids,
        test_ids,
        feature_mean,
        feature_std,
    )


# ============================================================
# 5. One training epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_x)
        log_probs = F.log_softmax(logits, dim=-1)

        # KL(P_target || P_prediction), same objective as RealWorldQA.
        loss = F.kl_div(
            log_probs,
            batch_y,
            reduction="batchmean",
        )

        loss.backward()
        optimizer.step()

        batch_size = batch_x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


# ============================================================
# 6. Prediction
# ============================================================

@torch.no_grad()
def predict(model, features, device):
    model.eval()
    features = features.to(device)
    logits = model(features)
    return torch.softmax(logits, dim=-1).cpu()


# ============================================================
# 7. Main
# ============================================================

def main():
    set_seed(args.seed)

    print("========== GPU Configuration ==========")
    print("Physical GPU:", args.gpus)
    print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 GPU 环境。")

    device = torch.device("cuda:0")
    print("Training device:", torch.cuda.get_device_name(0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        train_x,
        train_y,
        test_x,
        train_ids,
        test_ids,
        feature_mean,
        feature_std,
    ) = load_data()

    train_num = train_x.shape[0]
    test_num = test_x.shape[0]
    input_dim = train_x.shape[1]
    output_dim = train_y.shape[1]

    # DataLoader
    dataset = TensorDataset(train_x, train_y)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    # Same MLP dimensions as the RealWorldQA network.
    model = HeadImportancePredictor(
        input_dim=input_dim,
        hidden1=1024,
        hidden2=512,
        output_dim=output_dim,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("\n========== Model ==========")
    print(model)
    print(f"Trainable parameters: {total_params:,}")
    print(f"Input dimension: {input_dim}")
    print(f"Output dimension: {output_dim}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    # Global mean target distribution: fixed-weight baseline.
    mean_target_weights = train_y.mean(dim=0)
    mean_target_weights = mean_target_weights / mean_target_weights.sum()

    print("\n========== Start ChartQA Training ==========")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Dropout: {args.dropout}")
    print(f"Training samples: {train_num}")
    print("Validation split: None")
    print("Test samples are NOT used during training.")

    best_train_loss = float("inf")
    best_epoch = -1
    best_state = None
    training_log = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            loader,
            optimizer,
            device,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_kl_loss": float(train_loss),
            "learning_rate": float(current_lr),
        }
        training_log.append(record)

        if train_loss < best_train_loss:
            best_train_loss = train_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"Train KL Loss: {train_loss:.8f} "
                f"Best: {best_train_loss:.8f} "
                f"LR: {current_lr:.8e}"
            )

    if best_state is None:
        raise RuntimeError("训练失败，没有得到有效模型参数。")

    # Save the checkpoint with the lowest training loss.
    # This is NOT a validation-selected checkpoint.
    model.load_state_dict(best_state)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "mean_target_weights": mean_target_weights,
        "input_dim": input_dim,
        "hidden1": 1024,
        "hidden2": 512,
        "output_dim": output_dim,
        "dropout": args.dropout,
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "seed": args.seed,
        "dataset": "ChartQA",
    }

    model_path = output_dir / "best_model.pt"
    torch.save(checkpoint, model_path)

    print("\n========== Training Completed ==========")
    print("Best epoch:", best_epoch)
    print("Best training KL loss:", best_train_loss)
    print("Model saved:", model_path)

    # Save training log.
    log_path = output_dir / "training_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "ChartQA",
                "config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                    "weight_decay": args.weight_decay,
                    "dropout": args.dropout,
                    "seed": args.seed,
                    "train_samples": train_num,
                    "test_samples": test_num,
                    "input_dim": input_dim,
                    "output_dim": output_dim,
                },
                "best_epoch": best_epoch,
                "best_train_loss": best_train_loss,
                "history": training_log,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("Training log saved:", log_path)

    # Predict on the held-out ChartQA test features.
    print(f"\n========== Testing on {test_num} ChartQA Samples ==========")

    predictions = predict(model, test_x, device)

    assert predictions.shape == (test_num, output_dim)
    assert torch.isfinite(predictions).all()
    assert torch.allclose(
        predictions.sum(dim=1),
        torch.ones(test_num),
        atol=1e-5,
    )

    top1_heads = predictions.argmax(dim=1)
    entropy = -(
        predictions * predictions.clamp(min=1e-12).log()
    ).sum(dim=1)

    mean_baseline = mean_target_weights.unsqueeze(0).repeat(
        predictions.shape[0], 1
    )

    prediction_package = {
        "sample_ids": test_ids,
        "predicted_weights": predictions,
        "mean_baseline_weights": mean_baseline,
        "top1_heads": top1_heads,
        "entropy": entropy,
        "best_epoch": best_epoch,
    }

    prediction_path = output_dir / "test_predictions.pt"
    torch.save(prediction_package, prediction_path)

    print("Prediction shape:", tuple(predictions.shape))
    print("Prediction row sum:", predictions.sum(dim=1)[:5])
    print("Top-1 Head examples:", top1_heads[:20].tolist())
    print("Mean prediction entropy:", entropy.mean().item())
    print("Predictions saved:", prediction_path)

    # Mean predicted importance for each head.
    mean_predicted_weights = predictions.mean(dim=0)

    print("\n========== Mean Predicted Head Weights ==========")
    sorted_heads = torch.argsort(mean_predicted_weights, descending=True)

    for head_id in sorted_heads.tolist():
        print(
            f"Head {head_id:02d}: "
            f"{mean_predicted_weights[head_id].item():.6f}"
        )

    print("\n========== ALL CHARTQA TASKS COMPLETED ==========")
    print("Model:", model_path)
    print("Log:", log_path)
    print("Predictions:", prediction_path)


if __name__ == "__main__":
    main()
