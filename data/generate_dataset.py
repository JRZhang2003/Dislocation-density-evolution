"""Generate physics-driven synthetic dataset for two-dislocation system."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict

import numpy as np

# Allow running as:
# 1) python data/generate_dataset.py
# 2) python -m data.generate_dataset
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.physics import relative_position_minimum_image, tau_image, tau_internal, velocity_linear_mobility


def build_dataset(
    num_samples: int,
    box_lx: float,
    box_ly: float,
    tau_ext_min: float,
    tau_ext_max: float,
    mobility: float,
    burgers: float,
    core_eps: float,
    image_order: int,
    seed: int,
    velocity_mode: str,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    # Dislocation core positions in units of b (dimensionless).
    x1 = rng.uniform(-0.5 * box_lx, 0.5 * box_lx, size=num_samples).astype(np.float32)
    y1 = rng.uniform(-0.5 * box_ly, 0.5 * box_ly, size=num_samples).astype(np.float32)
    x2 = rng.uniform(-0.5 * box_lx, 0.5 * box_lx, size=num_samples).astype(np.float32)
    y2 = rng.uniform(-0.5 * box_ly, 0.5 * box_ly, size=num_samples).astype(np.float32)

    # Four sign combinations: ++, +-, -+, --.
    sign_pairs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.int8)
    pair_idx = rng.integers(0, 4, size=num_samples)
    s1 = sign_pairs[pair_idx, 0].astype(np.float32)
    s2 = sign_pairs[pair_idx, 1].astype(np.float32)
    s1s2 = (s1 * s2).astype(np.float32)

    tau_ext = rng.uniform(tau_ext_min, tau_ext_max, size=num_samples).astype(np.float32)

    x_geom, y_geom = relative_position_minimum_image(x1, y1, x2, y2, box_lx=box_lx, box_ly=box_ly)
    x_geom = x_geom.astype(np.float32)
    y_geom = y_geom.astype(np.float32)

    tau_int_local = tau_internal(x_geom, y_geom, s1s2, core_eps=core_eps).astype(np.float32)
    tau_img = tau_image(
        x_geom=x_geom,
        y_geom=y_geom,
        s1s2=s1s2,
        box_lx=box_lx,
        box_ly=box_ly,
        image_order=image_order,
        core_eps=core_eps,
    ).astype(np.float32)

    v = velocity_linear_mobility(
        tau_ext=tau_ext,
        tau_int_local=tau_int_local,
        tau_image_field=tau_img,
        mobility=mobility,
        burgers=burgers,
        s1=s1,
        use_dislocation_sign=(velocity_mode == "legacy"),
    ).astype(np.float32)

    return {
        "x_geom": x_geom,
        "y_geom": y_geom,
        "s1": s1,
        "s2": s2,
        "s1s2": s1s2,
        "tau_ext": tau_ext,
        "tau_int_local": tau_int_local,
        "tau_image": tau_img,
        # Backward-compatible alias expected by some previous scripts.
        "tau_int": tau_int_local,
        "v": v,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "meta_box_lx": np.array([box_lx], dtype=np.float32),
        "meta_box_ly": np.array([box_ly], dtype=np.float32),
        "meta_core_eps": np.array([core_eps], dtype=np.float32),
        "meta_image_order": np.array([float(image_order)], dtype=np.float32),
        "meta_mobility": np.array([mobility], dtype=np.float32),
        "meta_burgers": np.array([burgers], dtype=np.float32),
        "meta_velocity_legacy_flag": np.array([1.0 if velocity_mode == "legacy" else 0.0], dtype=np.float32),
    }


def save_transparent_table(
    data: Dict[str, np.ndarray],
    path: str,
    max_rows: int,
    seed: int,
    save_all: bool,
) -> int:
    n = data["v"].shape[0]
    if save_all or max_rows <= 0 or max_rows >= n:
        idx = np.arange(n, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_rows, replace=False))

    ext = os.path.splitext(path)[1].lower()
    delimiter = "\t" if ext == ".txt" else ","

    header = [
        "sample_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "x_geom",
        "y_geom",
        "r_geom",
        "s1",
        "s2",
        "s1s2",
        "tau_ext",
        "tau_int_local",
        "tau_image",
        "v_true",
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(header)
        for i in idx:
            xg = float(data["x_geom"][i])
            yg = float(data["y_geom"][i])
            row = [
                int(i),
                float(data["x1"][i]),
                float(data["y1"][i]),
                float(data["x2"][i]),
                float(data["y2"][i]),
                xg,
                yg,
                float(np.sqrt(xg * xg + yg * yg)),
                int(data["s1"][i]),
                int(data["s2"][i]),
                int(data["s1s2"][i]),
                float(data["tau_ext"][i]),
                float(data["tau_int_local"][i]),
                float(data["tau_image"][i]),
                float(data["v"][i]),
            ]
            writer.writerow(row)
    return int(idx.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate two-dislocation DDD-like dataset.")
    parser.add_argument("--num-samples", type=int, default=200000, help="Number of samples.")
    parser.add_argument("--box-lx", type=float, default=256.0, help="Periodic box length in x (unit: b).")
    parser.add_argument("--box-ly", type=float, default=256.0, help="Periodic box length in y (unit: b).")
    parser.add_argument("--tau-ext-min", type=float, default=-2.0, help="Min external shear stress.")
    parser.add_argument("--tau-ext-max", type=float, default=2.0, help="Max external shear stress.")
    parser.add_argument("--mobility", type=float, default=1.0, help="Linear mobility coefficient M.")
    parser.add_argument("--burgers", type=float, default=1.0, help="Burgers vector magnitude b.")
    parser.add_argument("--core-eps", type=float, default=1e-3, help="Core regularization epsilon.")
    parser.add_argument(
        "--image-order",
        type=int,
        default=3,
        help="Image lattice truncation order for tau_image summation.",
    )
    parser.add_argument(
        "--velocity-mode",
        type=str,
        choices=["compatible", "legacy"],
        default="compatible",
        help=(
            "compatible: v=M*b*(tau_ext+tau_int_local+tau_image), strictly compatible with model formula; "
            "legacy: v=M*b*s1*(tau_ext+tau_int_local+tau_image), kept only for backward compatibility."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--transparent-path",
        type=str,
        default="",
        help="Output path for transparent tabular file (.csv/.txt). Default: <output>_transparent.csv",
    )
    parser.add_argument(
        "--transparent-max-rows",
        type=int,
        default=50000,
        help="Max rows to export into transparent table (ignored when --transparent-all).",
    )
    parser.add_argument(
        "--transparent-all",
        action="store_true",
        help="Export all generated rows to transparent table.",
    )
    parser.add_argument(
        "--transparent-seed",
        type=int,
        default=123,
        help="Sampling seed for transparent table when exporting subset.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/datasets/dislocation_velocity.npz",
        help="Output .npz dataset path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = build_dataset(
        num_samples=args.num_samples,
        box_lx=args.box_lx,
        box_ly=args.box_ly,
        tau_ext_min=args.tau_ext_min,
        tau_ext_max=args.tau_ext_max,
        mobility=args.mobility,
        burgers=args.burgers,
        core_eps=args.core_eps,
        image_order=args.image_order,
        seed=args.seed,
        velocity_mode=args.velocity_mode,
    )

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(args.output, **data)

    transparent_path = args.transparent_path
    if transparent_path == "":
        base, _ = os.path.splitext(args.output)
        transparent_path = f"{base}_transparent.csv"
    n_export = save_transparent_table(
        data=data,
        path=transparent_path,
        max_rows=args.transparent_max_rows,
        seed=args.transparent_seed,
        save_all=bool(args.transparent_all),
    )

    print(f"Saved dataset: {args.output}")
    print(f"Samples: {args.num_samples}")
    print(f"Saved transparent table: {transparent_path} ({n_export} rows)")
    print("Fields:", ", ".join(sorted(data.keys())))


if __name__ == "__main__":
    main()
