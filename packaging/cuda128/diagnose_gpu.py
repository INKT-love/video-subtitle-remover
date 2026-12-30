"""Check the actual CUDA wheel and optionally execute GPU kernels."""
from pathlib import Path
import argparse
import json
import platform
import sys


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
        "cuda_available": torch.cuda.is_available(), "ocr_device": "cpu", "gpu_execution_test": "not run",
    }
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
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-no-gpu", action="store_true")
    args = parser.parse_args()
    result = diagnose()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    (Path(__file__).resolve().parent / "gpu-diagnostic.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if args.allow_no_gpu or result["cuda_available"] else 1)
