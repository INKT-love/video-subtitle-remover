"""Portable-runtime checks for the CPU-only hosted Windows runner."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT / "app")
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["imports", "gui", "models", "ocr", "video"])
    mode = parser.parse_args().mode
    if mode == "imports":
        # Match the application startup order: torch before Paddle's native DLLs.
        import torch, torchvision
        import av, cv2, numpy, paddle, paddleocr, onnx, onnxruntime
        import win32api, pythoncom, showinfm
        import importlib.metadata
        from backend.main import SubtitleRemover
        assert av.__version__ == "17.0.0"
        assert onnxruntime.__version__ == "1.26.0"
        assert "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        distributions = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
        assert "onnxruntime-gpu" in distributions and "onnxruntime" not in distributions
        print("Application and native dependencies imported successfully", flush=True)
    elif mode == "gui":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QTimer
        from backend.config import config
        config.checkUpdateOnStartup.value = False
        from gui import SubtitleExtractorGUI
        app = QApplication([])
        window = SubtitleExtractorGUI()
        window.show()
        QTimer.singleShot(1500, window.close)
        QTimer.singleShot(2000, app.quit)
        app.exec()
        print("GUI initialized and closed successfully", flush=True)
    elif mode == "models":
        import gc
        import numpy as np
        import torch
        from backend.tools.model_config import ModelConfig
        from backend.inpaint.sttn_auto_inpaint import STTNInpaint
        from backend.inpaint.sttn_det_inpaint import STTNDetInpaint
        from backend.inpaint.lama_inpaint import LamaInpaint
        from backend.inpaint.propainter_inpaint import PropainterInpaint
        model = ModelConfig()
        device = torch.device("cpu")
        for cls, path in ((STTNInpaint, model.STTN_AUTO_MODEL_PATH), (STTNDetInpaint, model.STTN_DET_MODEL_PATH)):
            instance = cls(device, path)
            assert next(instance.model.parameters()).device.type == "cpu"
            del instance
            gc.collect()
        lama = LamaInpaint(device, str(Path(model.LAMA_MODEL_DIR) / "big-lama.pt"))
        result = lama.inpaint(np.full((64, 128, 3), 100, dtype=np.uint8), np.zeros((64, 128), dtype=np.uint8))
        assert result.shape == (64, 128, 3)
        del lama
        gc.collect()
        for filename in ("raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth"):
            weights = torch.load(Path(model.PROPAINTER_MODEL_DIR) / filename, map_location="cpu")
            assert isinstance(weights, dict) and weights
            del weights
        subprocess.run([str(ROOT / "app/backend/ffmpeg/win_x64/ffmpeg.exe"), "-version"], check=True)
        print("All model weights loaded; LaMa CPU inference and FFmpeg passed", flush=True)
    elif mode == "ocr":
        import gc
        import cv2
        import numpy as np
        from backend.tools.subtitle_detect import SubtitleDetect
        from backend.tools.hardware_accelerator import HardwareAccelerator
        from backend.config import config
        from backend.tools.constant import SubtitleDetectMode
        import paddle
        paddle.disable_signal_handler()
        from paddleocr import TextDetection
        image = np.full((160, 640, 3), 230, dtype=np.uint8)
        cv2.putText(image, "CUDA BUILD TEST", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        HardwareAccelerator.instance().set_enabled(False)
        results = []
        for detect_mode in (SubtitleDetectMode.PP_OCRv5_SERVER, SubtitleDetectMode.PP_OCRv5_MOBILE):
            config.subtitleDetectMode.value = detect_mode
            detector = SubtitleDetect.__new__(SubtitleDetect)
            detector.sub_areas = []
            result = detector.detect_subtitle(image)
            assert result, "OCR did not detect synthetic test text"
            assert detector.text_detector.execution_provider == "CPUExecutionProvider"
            directory = detector.text_detector.model_path.parent
            reference = TextDetection(model_name=("PP-OCRv5_server_det" if directory.name == "ch_det" else "PP-OCRv5_mobile_det"),
                                      model_dir=str(directory), device="cpu", enable_hpi=False)
            expected = reference.predict(image)[0]['dt_polys']
            actual = detector.text_detector.predict(image)[0]['dt_polys']
            assert len(expected) == len(actual) > 0, (expected, actual)
            # Conversion must preserve text localization, including input channel order.
            expected_boxes = [(p.min(0), p.max(0)) for p in expected]
            for polygon in actual:
                low, high = polygon.min(0), polygon.max(0)
                overlaps = []
                for ref_low, ref_high in expected_boxes:
                    intersection = np.maximum(0, np.minimum(high, ref_high) - np.maximum(low, ref_low)).prod()
                    union = (high - low).prod() + (ref_high - ref_low).prod() - intersection
                    overlaps.append(intersection / max(float(union), 1))
                assert max(overlaps) > 0.9, (expected, actual)
            results.append({"model": directory.name, "boxes": len(result), "provider": "CPUExecutionProvider", "paddle_reference_iou": ">0.9"})
            del detector, reference
            gc.collect()
        (ROOT / "ocr-validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("Both ONNX detection models match the original Paddle text localization", flush=True)
    elif mode == "video":
        import cv2
        import numpy as np
        from backend.config import config
        from backend.tools.constant import InpaintMode, SubtitleDetectMode
        from backend.main import SubtitleRemover
        from backend.tools.ffmpeg_cli import FFmpegCLI
        directory = ROOT / "validation-output"
        directory.mkdir(exist_ok=True)
        raw = directory / "synthetic-raw.mp4"
        source = directory / "synthetic-input.mp4"
        target = directory / "synthetic-output.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 4, (640, 192))
        for index in range(4):
            frame = np.full((192, 640, 3), 160 + index, dtype=np.uint8)
            cv2.putText(frame, "CUDA BUILD TEST", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
            writer.write(frame)
        writer.release()
        subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-y", "-loglevel", "error", "-i", str(raw),
                        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", str(source)], check=True)
        config.hardwareAcceleration.value = False
        config.inpaintMode.value = InpaintMode.STTN_DET
        config.subtitleDetectMode.value = SubtitleDetectMode.PP_OCRv5_MOBILE
        remover = SubtitleRemover(str(source))
        remover.video_out_path = str(target)
        remover.run()
        assert remover.isFinished and target.is_file() and target.stat().st_size > 1000
        cap = cv2.VideoCapture(str(target))
        decoded = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            assert image.shape[:2] == (192, 640)
            decoded += 1
        cap.release()
        assert decoded == 4, decoded
        subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-v", "error", "-i", str(target), "-f", "null", "-"], check=True)
        print("Full video path passed: ONNX detection, STTN repair, encoding, audio muxing, 4 decoded frames", flush=True)
    (ROOT / f"validation-{mode}.json").write_text(json.dumps({"test": mode, "status": "passed"}), encoding="utf-8")


if __name__ == "__main__":
    main()
