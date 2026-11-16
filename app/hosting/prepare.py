"""Build an allowlisted browser-upload archive for Vercel Drop."""

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


APP = Path(__file__).resolve().parents[1]
HOSTING = APP / "hosting"
ONNX = Path(os.environ.get("DASHCAM_ONNX_DIR", APP / "onnx"))
PREPROCESSING = {
    "FRAME_SIZE", "CROP_ROWS", "WORK_SIZE", "FLOW_SIZE", "align_frame", "prepare_frame", "dense_flow",
}
MODELS = ("CNN.onnx", "CNN-GRU.onnx", "CNN-Transformer.onnx", "Inference.py", "Model-Manifest.json")


def export_preprocessing(path: Path) -> None:
    source = (APP.parent / "dataset.py").read_text()
    nodes = ast.parse(source).body
    functions = []
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in PREPROCESSING:
            functions.append(ast.get_source_segment(source, node))
    if len(functions) != len(PREPROCESSING):
        raise ValueError("The preprocessing interface has changed.")
    path.write_text("import cv2\nimport numpy as np\n\n\n" + "\n\n\n".join(functions) + "\n")


def stage(directory: Path) -> None:
