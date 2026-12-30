"""Convert the two upstream detection models once while building the artifact."""
from pathlib import Path
import argparse
import hashlib
import json

# The isolated converter has no Torch dependency. If shared with the app,
# preserve the native library load order required on Windows.
try:
    import torch
except ModuleNotFoundError:
    pass
import onnx
import paddle2onnx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    reports = []
    for name in ("ch_det", "ch_det_fast"):
        directory = args.models / name
        target = directory / "inference.onnx"
        paddle2onnx.export(
            model_filename=str(directory / "inference.json"),
            params_filename=str(directory / "inference.pdiparams"),
            save_file=str(target),
            opset_version=17,
            auto_upgrade_opset=True,
            enable_onnx_checker=True,
            optimize_tool="None",
        )
        model = onnx.load(str(target))
        onnx.checker.check_model(model)
        with target.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        reports.append({"model": name, "bytes": target.stat().st_size, "sha256": digest,
                        "inputs": [i.name for i in model.graph.input],
                        "outputs": [o.name for o in model.graph.output]})
        print(f"Validated ONNX model: {name}", flush=True)
    (args.models / "onnx-export.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
