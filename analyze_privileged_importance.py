"""Export feature importance for a trained privileged-skip model."""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from models.privileged_velocity_model import FeatureImportance, PrivilegedDislocationVelocityModel
from analyze_privileged_results import (
    gradient_x_input_importance,
    load_privileged_inference_bundle,
    permutation_importance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot privileged model feature importance.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path, e.g. best_model.pt.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for CSV/PNG outputs.")
    parser.add_argument("--top-k", type=int, default=32, help="Number of features in horizontal bar chart.")
    parser.add_argument("--dataset-path", type=str, default="", help="Optional dataset path for permutation importance.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu when dataset-path is provided.")
    parser.add_argument("--batch-size", type=int, default=16384, help="Batch size when dataset-path is provided.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers when dataset-path is provided.")
    return parser.parse_args()


def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_feature_importance_csv(importances: dict[str, FeatureImportance], path: str) -> None:
    primary = next(iter(importances.values()))
    order = np.argsort(primary.scores)[::-1]
    maps = {name: dict(zip(imp.names, imp.scores)) for name, imp in importances.items()}
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", *importances.keys()])
        for idx in order:
            feature = primary.names[int(idx)]
            writer.writerow([feature, *[float(maps[name][feature]) for name in importances.keys()]])


def plot_feature_importance(importance: FeatureImportance, path: str, top_k: int, xlabel: str) -> None:
    top = importance.topk(top_k)
    names = top.names[::-1]
    scores = top.scores[::-1]
    height = max(5.0, 0.28 * len(names) + 1.5)

    plt.figure(figsize=(9.5, height))
    y = np.arange(len(names))
    plt.barh(y, scores, color="#2f6f73")
    plt.yticks(y, names, fontsize=8)
    plt.xlabel(xlabel)
    plt.title("Internal Stress Detector Feature Importance")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=260)
    plt.close()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt = load_checkpoint(args.checkpoint)
    cfg = ckpt["config"]
    feature_names = [str(x) for x in ckpt["feature_names"]]
    model_cfg = cfg["model"]
    model = PrivilegedDislocationVelocityModel(
        inner_dim=len(feature_names),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        depth=int(model_cfg.get("depth", 3)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        activation=str(model_cfg.get("activation", "silu")),
        init_w_ext=float(model_cfg.get("init_w_ext", 1.0)),
        init_w_inner=float(model_cfg.get("init_w_inner", 1.0)),
        use_feature_gates=bool(model_cfg.get("use_feature_gates", True)),
        gate_init=float(model_cfg.get("gate_init", 0.95)),
        feature_names=feature_names,
        detector_type=str(model_cfg.get("detector_type", "mlp")),
        token_hidden_dim=int(model_cfg.get("token_hidden_dim", 128)),
        token_depth=int(model_cfg.get("token_depth", 3)),
        token_out_dim=int(model_cfg.get("token_out_dim", 32)),
        use_log_r2=bool(model_cfg.get("use_log_r2", True)),
        use_geometric_token_features=bool(model_cfg.get("use_geometric_token_features", True)),
        angular_order=int(model_cfg.get("angular_order", 4)),
        radial_rbf_dim=int(model_cfg.get("radial_rbf_dim", 12)),
        radial_log_min=float(model_cfg.get("radial_log_min", -12.5)),
        radial_log_max=float(model_cfg.get("radial_log_max", -0.7)),
        token_eps=float(model_cfg.get("token_eps", 1.0e-12)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.dataset_path:
        bundle = load_privileged_inference_bundle(
            dataset_path=args.dataset_path,
            checkpoint_path=args.checkpoint,
            device_name=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        importance = permutation_importance(bundle, batch_size=args.batch_size)
        importances = {
            "permutation_delta_mse": importance,
            "gradient_x_input": gradient_x_input_importance(bundle),
            "feature_gate": bundle.model.gate_importance(bundle.feature_names),
        }
        xlabel = "Permutation importance: ΔMSE after feature shuffling"
    else:
        importance = model.input_weight_importance(feature_names)
        importances = {
            "gate_times_first_layer_weight": importance,
            "feature_gate": model.gate_importance(feature_names),
        }
        xlabel = "Gate-weighted mean absolute first-layer weight"
    csv_path = os.path.join(args.output_dir, "feature_importance.csv")
    png_path = os.path.join(args.output_dir, "feature_importance.png")
    save_feature_importance_csv(importances, csv_path)
    plot_feature_importance(importance, png_path, top_k=int(args.top_k), xlabel=xlabel)
    print(f"Saved: {csv_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
