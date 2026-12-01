"""Inference arguments shared by the exporter and the interactive viewer."""

import argparse
from pathlib import Path

import torch

from .inference import DEFAULT_RATIOS, ScenePrediction, predict_scene
from .model import load_model


def add_inference_options(parser: argparse.ArgumentParser, *, require_inputs: bool) -> None:
    group = parser.add_argument_group("Inference from images")
    group.add_argument("--checkpoint", type=Path, required=require_inputs, help="Full 16-D DA3Part Giant .bin/.pt or .safetensors checkpoint")
    group.add_argument("--images", nargs="+", type=Path, required=require_inputs, help="One image directory (sorted by filename), or files in view order")
    group.add_argument("--target-size", type=int, default=504, help="Resize long edge before 14-pixel patch alignment (default: 504)")
    group.add_argument("--cluster-ratios", nargs="+", type=float, default=DEFAULT_RATIOS, help="Fractions of initial clusters in (0,1] (default: 1 .5 .1)")
    group.add_argument("--device", help="Torch device, e.g. cuda:0 or cpu (default: CUDA if available)")


def predict_from_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ScenePrediction:
    if args.target_size < 14 or any(not 0 < r <= 1 for r in args.cluster_ratios):
        parser.error("--target-size must be >= 14 and --cluster-ratios must lie in (0, 1]")
    model = load_model(args.checkpoint, args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return predict_scene(model, args.images, target_size=args.target_size, cluster_ratios=args.cluster_ratios)
