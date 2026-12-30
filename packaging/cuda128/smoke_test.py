"""Portable-runtime checks for the CPU-only hosted Windows runner."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT / "app")
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["imports", "gui", "models", "ocr"])
    mode = parser.parse_args().mode
    if mode == "imports":
        # Match the application startup order: torch before Paddle's native DLLs.
        import torch, torchvision
        import av, cv2, numpy, paddle, paddleocr
        from backend.main import SubtitleRemover
        assert av.__version__ == "17.0.0"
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
        import cv2
        import numpy as np
        from backend.tools.subtitle_detect import SubtitleDetect
        image = np.full((160, 640, 3), 230, dtype=np.uint8)
        cv2.putText(image, "CUDA BUILD TEST", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        detector = SubtitleDetect(str(ROOT / "unused.mp4"))
        result = detector.detect_subtitle(image)
        assert result, "OCR did not detect synthetic test text"
        print(f"PP-OCRv5 detected {len(result)} text regions", flush=True)


if __name__ == "__main__":
    main()
