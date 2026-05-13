"""Unified CLI for generate/train/evaluate."""

from __future__ import annotations

import argparse
import subprocess
import sys


def _run(cmd: list[str]) -> None:
    out = subprocess.run(cmd, check=False)
    if out.returncode != 0:
        raise SystemExit(out.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Physics-driven dislocation velocity project CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate dataset.")
    gen.add_argument("--num-samples", type=int, default=200000)
    gen.add_argument("--box-lx", type=float, default=256.0)
    gen.add_argument("--box-ly", type=float, default=256.0)
    gen.add_argument("--tau-ext-min", type=float, default=-0.02)
    gen.add_argument("--tau-ext-max", type=float, default=0.02)
    gen.add_argument("--mobility", type=float, default=1.0)
    gen.add_argument("--burgers", type=float, default=1.0)
    gen.add_argument("--core-eps", type=float, default=1e-3)
    gen.add_argument("--image-order", type=int, default=3)
    gen.add_argument("--velocity-mode", type=str, choices=["compatible", "legacy"], default="compatible")
    gen.add_argument("--transparent-path", type=str, default="")
    gen.add_argument("--transparent-max-rows", type=int, default=50000)
    gen.add_argument("--transparent-all", action="store_true")
    gen.add_argument("--transparent-seed", type=int, default=123)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--output", type=str, default="artifacts/datasets/dislocation_velocity.npz")

    tr = sub.add_parser("train", help="Train model.")
    tr.add_argument("--config", type=str, default="configs/default_config.json")
    tr.add_argument("--dataset-path", type=str, default=None)
    tr.add_argument("--output-dir", type=str, default="artifacts/runs/base")
    tr.add_argument("--resume-from", type=str, default=None)

    trp = sub.add_parser("train-privileged", help="Train privileged-skip environment model.")
    trp.add_argument("--config", type=str, default="configs/privileged_config.json")
    trp.add_argument("--dataset-path", type=str, default=None)
    trp.add_argument("--output-dir", type=str, default="artifacts/runs/privileged")
    trp.add_argument("--resume-from", type=str, default=None)

    ev = sub.add_parser("evaluate", help="Evaluate checkpoint.")
    ev.add_argument("--dataset-path", type=str, required=True)
    ev.add_argument("--checkpoint", type=str, required=True)
    ev.add_argument("--batch-size", type=int, default=8192)
    ev.add_argument("--num-workers", type=int, default=16)
    ev.add_argument("--device", type=str, default="cuda")

    evp = sub.add_parser("evaluate-privileged", help="Evaluate privileged-skip checkpoint.")
    evp.add_argument("--dataset-path", type=str, required=True)
    evp.add_argument("--checkpoint", type=str, required=True)
    evp.add_argument("--output-dir", type=str, default="")
    evp.add_argument("--batch-size", type=int, default=16384)
    evp.add_argument("--num-workers", type=int, default=0)
    evp.add_argument("--device", type=str, default="cuda")

    an = sub.add_parser("analyze", help="Analyze run and export PNG figures.")
    an.add_argument("--run-dir", type=str, required=True)
    an.add_argument("--dataset-path", type=str, required=True)
    an.add_argument("--checkpoint", type=str, default=None)
    an.add_argument("--device", type=str, default="cuda")
    an.add_argument("--num-workers", type=int, default=0)
    an.add_argument("--compare-samples", type=int, default=60)
    an.add_argument("--field-grid", type=int, default=181)
    an.add_argument("--font-family", type=str, default="DejaVu Sans")
    an.add_argument("--plot-dpi", type=int, default=360)
    an.add_argument("--quiver-stride", type=int, default=12)
    an.add_argument("--s1-fixed", type=float, default=1.0)
    an.add_argument("--s2-fixed", type=float, default=1.0)

    anp = sub.add_parser("analyze-privileged", help="Analyze privileged run and export PNG figures.")
    anp.add_argument("--run-dir", type=str, required=True)
    anp.add_argument("--dataset-path", type=str, required=True)
    anp.add_argument("--checkpoint", type=str, default=None)
    anp.add_argument("--device", type=str, default="cuda")
    anp.add_argument("--batch-size", type=int, default=16384)
    anp.add_argument("--num-workers", type=int, default=0)
    anp.add_argument("--compare-samples", type=int, default=80)
    anp.add_argument("--field-grid", type=int, default=181)
    anp.add_argument("--font-family", type=str, default="DejaVu Sans")
    anp.add_argument("--plot-dpi", type=int, default=360)
    anp.add_argument("--quiver-stride", type=int, default=12)
    anp.add_argument("--top-k", type=int, default=32)
    anp.add_argument("--s1-fixed", type=float, default=1.0)
    anp.add_argument("--s2-fixed", type=float, default=1.0)

    imp = sub.add_parser("importance-privileged", help="Export privileged model feature-importance chart.")
    imp.add_argument("--checkpoint", type=str, required=True)
    imp.add_argument("--output-dir", type=str, required=True)
    imp.add_argument("--top-k", type=int, default=32)
    imp.add_argument("--dataset-path", type=str, default="")
    imp.add_argument("--device", type=str, default="cuda")
    imp.add_argument("--batch-size", type=int, default=16384)
    imp.add_argument("--num-workers", type=int, default=0)

    eq = sub.add_parser("derive-equation", help="Distill privileged model into a sparse evolution equation.")
    eq.add_argument("--run-dir", type=str, default="artifacts/runs/privileged_v1")
    eq.add_argument("--dataset-path", type=str, default="artifacts/datasets/dislocation_velocity_privileged.npz")
    eq.add_argument("--checkpoint", type=str, default="")
    eq.add_argument("--device", type=str, default="cuda")
    eq.add_argument("--batch-size", type=int, default=16384)
    eq.add_argument("--num-workers", type=int, default=0)
    eq.add_argument("--top-k", type=int, default=16)
    eq.add_argument("--max-samples", type=int, default=80000)
    eq.add_argument("--alpha-grid", type=str, default="1e-10,3e-10,1e-9,3e-9,1e-8,3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4")
    eq.add_argument("--ridge-grid", type=str, default="0,1e-12,1e-10,1e-8,1e-6,1e-4,1e-3")
    eq.add_argument("--fit-method", type=str, choices=["lasso", "ridge_screen"], default="ridge_screen")
    eq.add_argument("--distill-target", type=str, choices=["model", "true"], default="model")
    eq.add_argument("--min-nonzero", type=int, default=5)
    eq.add_argument("--max-nonzero", type=int, default=64)
    eq.add_argument("--plot-dpi", type=int, default=300)
    eq.add_argument("--symbolic-library", type=str, choices=["primitive", "geometric", "kernel"], default="geometric")
    eq.add_argument("--basis-neighbor-ranks", type=int, default=2)
    eq.add_argument("--basis-angular-order", type=int, default=-1)
    eq.add_argument("--basis-rbf-dim", type=int, default=-1)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "generate":
        cmd = [
            sys.executable,
            "-m",
            "data.generate_dataset",
            "--num-samples",
            str(args.num_samples),
            "--box-lx",
            str(args.box_lx),
            "--box-ly",
            str(args.box_ly),
            "--tau-ext-min",
            str(args.tau_ext_min),
            "--tau-ext-max",
            str(args.tau_ext_max),
            "--mobility",
            str(args.mobility),
            "--burgers",
            str(args.burgers),
            "--core-eps",
            str(args.core_eps),
            "--image-order",
            str(args.image_order),
            "--seed",
            str(args.seed),
            "--velocity-mode",
            str(args.velocity_mode),
            "--transparent-path",
            str(args.transparent_path),
            "--transparent-max-rows",
            str(args.transparent_max_rows),
            "--transparent-seed",
            str(args.transparent_seed),
            "--output",
            str(args.output),
        ]
        if args.transparent_all:
            cmd += ["--transparent-all"]
        _run(cmd)
        return

    if args.command == "train":
        cmd = [sys.executable, "train.py", "--config", str(args.config), "--output-dir", str(args.output_dir)]
        if args.dataset_path is not None:
            cmd += ["--dataset-path", str(args.dataset_path)]
        if args.resume_from is not None:
            cmd += ["--resume-from", str(args.resume_from)]
        _run(cmd)
        return

    if args.command == "train-privileged":
        cmd = [sys.executable, "train_privileged.py", "--config", str(args.config), "--output-dir", str(args.output_dir)]
        if args.dataset_path is not None:
            cmd += ["--dataset-path", str(args.dataset_path)]
        if args.resume_from is not None:
            cmd += ["--resume-from", str(args.resume_from)]
        _run(cmd)
        return

    if args.command == "evaluate":
        cmd = [
            sys.executable,
            "evaluate.py",
            "--dataset-path",
            str(args.dataset_path),
            "--checkpoint",
            str(args.checkpoint),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--device",
            str(args.device),
        ]
        _run(cmd)
        return

    if args.command == "evaluate-privileged":
        cmd = [
            sys.executable,
            "evaluate_privileged.py",
            "--dataset-path",
            str(args.dataset_path),
            "--checkpoint",
            str(args.checkpoint),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--device",
            str(args.device),
        ]
        if args.output_dir:
            cmd += ["--output-dir", str(args.output_dir)]
        _run(cmd)
        return

    if args.command == "analyze":
        cmd = [
            sys.executable,
            "analyze_results.py",
            "--run-dir",
            str(args.run_dir),
            "--dataset-path",
            str(args.dataset_path),
            "--device",
            str(args.device),
            "--num-workers",
            str(args.num_workers),
            "--compare-samples",
            str(args.compare_samples),
            "--field-grid",
            str(args.field_grid),
            "--font-family",
            str(args.font_family),
            "--plot-dpi",
            str(args.plot_dpi),
            "--quiver-stride",
            str(args.quiver_stride),
            "--s1-fixed",
            str(args.s1_fixed),
            "--s2-fixed",
            str(args.s2_fixed),
        ]
        if args.checkpoint is not None:
            cmd += ["--checkpoint", str(args.checkpoint)]
        _run(cmd)
        return

    if args.command == "analyze-privileged":
        cmd = [
            sys.executable,
            "analyze_privileged_results.py",
            "--run-dir",
            str(args.run_dir),
            "--dataset-path",
            str(args.dataset_path),
            "--device",
            str(args.device),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--compare-samples",
            str(args.compare_samples),
            "--field-grid",
            str(args.field_grid),
            "--font-family",
            str(args.font_family),
            "--plot-dpi",
            str(args.plot_dpi),
            "--quiver-stride",
            str(args.quiver_stride),
            "--top-k",
            str(args.top_k),
            "--s1-fixed",
            str(args.s1_fixed),
            "--s2-fixed",
            str(args.s2_fixed),
        ]
        if args.checkpoint is not None:
            cmd += ["--checkpoint", str(args.checkpoint)]
        _run(cmd)
        return

    if args.command == "importance-privileged":
        cmd = [
            sys.executable,
            "analyze_privileged_importance.py",
            "--checkpoint",
            str(args.checkpoint),
            "--output-dir",
            str(args.output_dir),
            "--top-k",
            str(args.top_k),
        ]
        if args.dataset_path:
            cmd += [
                "--dataset-path",
                str(args.dataset_path),
                "--device",
                str(args.device),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
            ]
        _run(cmd)
        return

    if args.command == "derive-equation":
        cmd = [
            sys.executable,
            "derive_evolution_equation.py",
            "--run-dir",
            str(args.run_dir),
            "--dataset-path",
            str(args.dataset_path),
            "--device",
            str(args.device),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--top-k",
            str(args.top_k),
            "--max-samples",
            str(args.max_samples),
            "--alpha-grid",
            str(args.alpha_grid),
            "--ridge-grid",
            str(args.ridge_grid),
            "--fit-method",
            str(args.fit_method),
            "--distill-target",
            str(args.distill_target),
            "--min-nonzero",
            str(args.min_nonzero),
            "--max-nonzero",
            str(args.max_nonzero),
            "--plot-dpi",
            str(args.plot_dpi),
            "--symbolic-library",
            str(args.symbolic_library),
            "--basis-neighbor-ranks",
            str(args.basis_neighbor_ranks),
            "--basis-angular-order",
            str(args.basis_angular_order),
            "--basis-rbf-dim",
            str(args.basis_rbf_dim),
        ]
        if args.checkpoint:
            cmd += ["--checkpoint", str(args.checkpoint)]
        _run(cmd)
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
