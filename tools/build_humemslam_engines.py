#!/usr/bin/env python3
"""Build the engine files used by the default HuMemSLAM configuration."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ocr", action="store_true", help="Use PaddleOCR instead")
    parser.add_argument("--workspace-gib", type=float, default=2.0)
    args = parser.parse_args()
    if args.workspace_gib <= 0:
        parser.error("--workspace-gib must be positive")

    tools = Path(__file__).resolve().parent
    weights = tools.parent / "weights"
    global_dir = weights / "global_descriptors"
    ocr_dir = weights / "ocr_onnx"
    places = weights / "resnet50_places365_embed.onnx"
    yolo = weights / "humanSLAM_YOLO_seg.pt"
    eigenplaces = global_dir / "eigenplaces_r18_512.onnx"
    inputs = [places, yolo]
    if not args.skip_ocr:
        inputs += [ocr_dir / name for name in (
            "PP-OCRv5_mobile_det.onnx", "en_PP-OCRv5_mobile_rec.onnx", "inference.yml",
        )]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        parser.error("Copy the required model files first:\n  " + "\n  ".join(missing))

    import torch
    from build_places365_embedding_engine import build_engine as build_places
    from export_global_descriptor_engine import build_engine as build_descriptor

    if not torch.cuda.is_available():
        parser.error("PyTorch cannot access CUDA. Check the GPU driver and PyTorch build.")
    torch.cuda.init()
    workspace = str(args.workspace_gib)

    def run(script, *options):
        subprocess.run([sys.executable, str(tools / script), *options], check=True)

    print("Building Places365", flush=True)
    build_places(places, places.with_suffix(".engine"))
    print("Building EigenPlaces", flush=True)
    if eigenplaces.is_file():
        build_descriptor(eigenplaces, eigenplaces.with_suffix(".engine"), args.workspace_gib)
    else:
        run("export_global_descriptor_engine.py", "--model", "eigenplaces_r18_512",
            "--output-dir", str(global_dir), "--workspace-gib", workspace)
    print("Building YOLO segmentation", flush=True)
    run("export_humemslam_yolo_engine.py", "--weights", str(yolo), "--workspace", workspace)
    if not args.skip_ocr:
        print("Building PP-OCRv5", flush=True)
        run("export_ocr_engines.py", "--onnx-dir", str(ocr_dir), "--workspace-gib", workspace)
    print(f"Engine build complete in {weights}")


if __name__ == "__main__":
    main()
