"""Build an offline Windows CUDA 12.8 portable distribution from this checkout."""
from pathlib import Path
import csv
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
import venv

SOURCE = Path(__file__).resolve().parents[2]
OUTPUT = SOURCE / "dist" / "VSR-1.4.0-CUDA12.8-R2-ONNX-Windows-x64"
RUNTIME = OUTPUT / "Python"
APP = OUTPUT / "app"


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")
    RUNTIME.mkdir(parents=True)
    archive = Path(os.environ.get("RUNNER_TEMP", SOURCE / "build")) / "python-3.12.10-embed-amd64.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip", archive)
    with zipfile.ZipFile(archive) as file:
        file.extractall(RUNTIME)
    (RUNTIME / "python312._pth").write_text("python312.zip\n.\nLib/site-packages\n../app\nimport site\n", encoding="ascii")
    packages = RUNTIME / "Lib" / "site-packages"
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--no-cache-dir", "--no-compile", "--no-warn-script-location",
        "--target", str(packages), "-r", str(Path(__file__).with_name("requirements.txt")),
        "--report", str(OUTPUT / "dependency-install-report.json"),
    ], check=True)
    for name in ("backend", "ui"):
        shutil.copytree(SOURCE / name, APP / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "train"))
    # Paddle2ONNX's Windows binary is linked to Paddle 3.1.1. Keep conversion
    # isolated from the application runtime to avoid mismatched native DLLs.
    converter = SOURCE / "build" / "onnx-converter"
    venv.EnvBuilder(with_pip=True).create(converter)
    convert_python = converter / "Scripts" / "python.exe"
    subprocess.run([
        str(convert_python), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
        "paddlepaddle==3.1.1", "paddle2onnx==2.1.0", "onnx==1.17.0", "protobuf==5.29.5",
        "numpy==2.2.5", "polygraphy==0.49.26",
        "setuptools==80.9.0", "wheel==0.45.1", "packaging==25.0",
    ], check=True)
    subprocess.run([
        str(convert_python), str(Path(__file__).with_name("export_onnx.py")), str(APP / "backend/models/V5"),
    ], check=True)
    shutil.copy2(APP / "backend/models/V5/onnx-export.json", OUTPUT / "onnx-export.json")
    (APP / "design").mkdir()
    shutil.copy2(SOURCE / "design/vsr.ico", APP / "design/vsr.ico")
    shutil.copy2(SOURCE / "gui.py", APP / "gui.py")
    shutil.copy2(SOURCE / "LICENSE", OUTPUT / "LICENSE")
    shutil.copy2(SOURCE / "README.md", OUTPUT / "UPSTREAM_README.md")
    # Merge only the staged copies of upstream model/FFmpeg pieces.
    for directory, filename in (
        (APP / "backend/models/big-lama", "big-lama.pt"),
        (APP / "backend/models/propainter", "ProPainter.pth"),
        (APP / "backend/ffmpeg/win_x64", "ffmpeg.exe"),
    ):
        with (directory / "fs_manifest.csv").open(newline="", encoding="utf-8-sig") as file:
            pieces = list(csv.DictReader(file))
        with (directory / filename).open("wb") as target:
            for piece in pieces:
                part = directory / piece["filename"]
                if part.stat().st_size != int(piece["filesize"]):
                    raise RuntimeError(f"Incomplete source model: {part}")
                with part.open("rb") as src:
                    shutil.copyfileobj(src, target)
        for piece in pieces:
            (directory / piece["filename"]).unlink()
        (directory / "fs_manifest.csv").unlink()
    for platform in ("linux_x64", "macos"):
        directory = (APP / "backend/ffmpeg" / platform).resolve()
        directory.relative_to(OUTPUT.resolve())
        shutil.rmtree(directory)
    for name in (
        "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
        "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcruntime140.dll", "vcruntime140_1.dll",
    ):
        file = Path(os.environ["SystemRoot"]) / "System32" / name
        if file.exists():
            shutil.copy2(file, RUNTIME / name)
    (APP / "config").mkdir(exist_ok=True)
    (APP / "config/config.json").write_text(json.dumps({
        "Main": {"HardwareAcceleration": True, "CheckUpdateOnStartup": False},
        "Window": {"Interface": "ch"},
    }, indent=2), encoding="utf-8")
    (APP / "launch.py").write_text(
        'import os, runpy\nfrom pathlib import Path\n'
        'if __name__ == "__main__":\n'
        '    os.chdir(Path(__file__).resolve().parent)\n'
        '    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")\n'
        '    import torch  # Load its native DLLs before Paddle, including in spawned workers.\n'
        '    runpy.run_path("gui.py", run_name="__main__")\n', encoding="utf-8")
    for name in ("diagnose_gpu.py", "smoke_test.py", "README_GPU_zh.md"):
        shutil.copy2(Path(__file__).with_name(name), OUTPUT / name)
    for name, args in (
        ("Start-GPU.cmd", '"%~dp0Python\\python.exe" -u -X utf8 launch.py %*'),
        ("CLI.cmd", '"%~dp0Python\\python.exe" -u -X utf8 backend\\main.py %*'),
        ("Check-GPU.cmd", '"%~dp0Python\\python.exe" -u -X utf8 "%~dp0diagnose_gpu.py" %*'),
    ):
        (OUTPUT / name).write_bytes((
            '@echo off\r\nsetlocal\r\ncd /d "%~dp0app"\r\n'
            'set PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True\r\n' + args +
            '\r\nset "VSR_EXIT=%ERRORLEVEL%"\r\n' +
            ('pause\r\n' if name == 'Check-GPU.cmd' else 'if not "%VSR_EXIT%"=="0" pause\r\n') +
            'exit /b %VSR_EXIT%\r\n').encode("ascii"))
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([
        str(compiler), "/nologo", "/target:winexe", "/platform:x64",
        "/reference:System.Windows.Forms.dll", f"/win32icon:{APP / 'design/vsr.ico'}",
        f"/out:{OUTPUT / 'VSR-GPU.exe'}", str(Path(__file__).with_name("Launcher.cs")),
    ], check=True)
    versions = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=[str(packages)]))
    (OUTPUT / "requirements-lock.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    (OUTPUT / "build-info.json").write_text(json.dumps({
        "upstream": "YaoFANGUK/video-subtitle-remover",
        "upstream_commit": "66241f64c1be5ea6673bb33d10862324258e97ad", "build_commit": sha,
        "python": "3.12.10", "cuda_runtime": "12.8", "torch": "2.7.1+cu128", "torchvision": "0.22.1+cu128",
        "package_revision": "R2-ONNX",
        "onnxruntime_gpu": "1.26.0", "onnx": "1.17.0",
        "ocr_device": "ONNX Runtime CUDA when hardware acceleration is enabled and CUDA is available; CPU otherwise",
        "onnx_converter": "isolated Paddle 3.1.1 / Paddle2ONNX 2.1.0; preconverted models bundled",
        "gpu_hardware_test": "not run on GitHub hosted runner; use Check-GPU.cmd on target hardware",
    }, indent=2), encoding="utf-8")
    subprocess.run([str(RUNTIME / "python.exe"), "-m", "pip", "check"], check=True)
    print(f"Portable build ready: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
