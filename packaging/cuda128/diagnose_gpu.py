"""Check the actual CUDA wheel and optionally execute GPU kernels."""
from pathlib import Path
import argparse
import json
import platform
import sys
import os


def diagnose():
    import torch
    import torchvision
    flags = torch._C._cuda_getArchFlags().split()
    targets = {"RTX 20": 75, "RTX 30": 86, "RTX 40": 89, "RTX 50": 120}
    compiled = [int(flag.removeprefix("sm_")) for flag in flags if flag.startswith("sm_")]
    coverage = {}
    for series, target in targets.items():
        matches = [x for x in compiled if x // 10 == target // 10 and x <= target]
        coverage[series] = {"target": f"sm_{target}", "compatible_cubin": f"sm_{max(matches)}" if matches else None}
    report = {
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "compiled_architectures": flags, "architecture_coverage": coverage,
        "cuda_available": torch.cuda.is_available(), "gpu_execution_test": "not run",
    }
    import onnx
    import onnxruntime as ort
    report["onnx"] = onnx.__version__
    report["onnxruntime"] = ort.__version__
    report["onnx_available_providers"] = ort.get_available_providers()
    report["ocr_device"] = "not tested (no CUDA device)"
    assert torch.version.cuda == "12.8", report
    assert all(entry["compatible_cubin"] for entry in coverage.values()), report
    if torch.cuda.is_available():
        report["device"] = torch.cuda.get_device_name(0)
        report["capability"] = torch.cuda.get_device_capability(0)
        with torch.inference_mode():
            x = torch.randn(1, 3, 32, 32, device="cuda")
            weight = torch.randn(4, 3, 3, 3, device="cuda")
            assert torch.isfinite(torch.nn.functional.conv2d(x, weight)).all()
            offset = torch.zeros(1, 18, 30, 30, device="cuda")
            assert torch.isfinite(torchvision.ops.deform_conv2d(x, offset, weight)).all()
            assert torch.isfinite(torch.fft.rfft2(x)).all()
            torch.cuda.synchronize()
        report["gpu_execution_test"] = "passed (convolution, deform_conv2d, FFT)"
        import cv2
        import numpy as np
        root = Path(__file__).resolve().parent
        os.chdir(root / "app")
        from backend.tools.onnx_text_detector import ONNXTextDetector
        models = root / "app/backend/models/V5"
        log_directory = root / "validation-output"
        log_directory.mkdir(exist_ok=True)
        image = np.full((160, 640, 3), 230, dtype=np.uint8)
        cv2.putText(image, "CUDA BUILD TEST", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        ocr_results = []
        for name in ("ch_det", "ch_det_fast"):
            detector = ONNXTextDetector(models / name, use_cuda=True, profile_prefix=log_directory / name)
            detections = detector.predict(image)
            assert len(detections[0]["dt_polys"]) > 0
            profile = Path(detector.session.end_profiling())
            events = json.loads(profile.read_text(encoding="utf-8"))
            cuda_nodes = [e for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CUDAExecutionProvider"]
            assert cuda_nodes, f"No CUDA nodes executed for {name}"
            ocr_results.append({"model": name, "provider": detector.execution_provider,
                                "boxes": len(detections[0]["dt_polys"]), "executed_cuda_nodes": len(cuda_nodes)})
            del detector
        report["ocr_device"] = "CUDAExecutionProvider (confirmed by per-node profiling)"
        report["ocr_models"] = ocr_results
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-no-gpu", action="store_true")
    args = parser.parse_args()
    result = diagnose()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    (Path(__file__).resolve().parent / "gpu-diagnostic.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if args.allow_no_gpu or result["cuda_available"] else 1)
