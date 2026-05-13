"""Standalone evaluation for the privileged-skip dislocation velocity model."""

from __future__ import annotations

import argparse
import json
import os

from analyze_privileged_results import compute_metrics, load_privileged_inference_bundle, save_metrics_json, write_predictions_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate privileged-skip model.")
    parser.add_argument("--dataset-path", type=str, required=True, help="Dataset npz path.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint .pt path.")
    parser.add_argument("--output-dir", type=str, default="", help="Optional directory for metrics/predictions.")
    parser.add_argument("--batch-size", type=int, default=16384, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_privileged_inference_bundle(
        dataset_path=args.dataset_path,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    metrics = compute_metrics(bundle)
    print(json.dumps(metrics, indent=2))

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        save_metrics_json(metrics, args.output_dir)
        write_predictions_csv(bundle, args.output_dir)


if __name__ == "__main__":
    main()
