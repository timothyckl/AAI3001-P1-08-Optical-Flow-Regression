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
    subprocess.run(
        [str(APP / "node_modules" / ".bin" / "vite"), "build", "--outDir", str(directory / "public")],
        cwd=APP, env={**os.environ, "VITE_VERCEL_UPLOADS": "1"}, check=True,
    )
    # Vercel needs the Blob SDK for signing. The browser assets are already built.
    package = json.loads((APP / "package.json").read_text())
    runtime = {"name": package["name"], "private": True, "type": "module",
               "dependencies": {"@vercel/blob": package["dependencies"]["@vercel/blob"]}}
    (directory / "package.json").write_text(json.dumps(runtime, indent=2) + "\n")
    for name in ("vercel.json", "requirements.txt"):
        shutil.copy2(HOSTING / name, directory / name)
    (directory / ".python-version").write_text("3.13\n")
    (directory / "api").mkdir()
    shutil.copy2(HOSTING / "blob.js", directory / "api" / "blob.js")
    shutil.copy2(HOSTING / "index.py", directory / "api" / "dashcam.py")
    package = directory / "app"
    (package / "onnx").mkdir(parents=True)
    for name in ("server.py", "storage.py", "inference.py"):
        shutil.copy2(HOSTING / name, package / name)
    shutil.copy2(APP / "video.py", package / "video.py")
    for name in MODELS:
        shutil.copy2(ONNX / name, package / "onnx" / name)
    export_preprocessing(directory / "dataset.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        stage(root)
        with ZipFile(args.archive, "x", compression=ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root))
    print(args.archive.resolve())


if __name__ == "__main__":
    main()
