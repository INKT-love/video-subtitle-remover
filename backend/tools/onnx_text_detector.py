"""Run the bundled PP-OCRv5 detection weights with ONNX Runtime.

PaddleX supplies its original preprocessing/postprocessing, without its optional
HPI/UltraInfer backend. CUDA libraries are supplied by the bundled PyTorch wheel.
"""
from pathlib import Path
import os

import numpy as np
import torch  # Its Windows DLLs must be loaded before Paddle/PaddleX.
import yaml


class ONNXTextDetector:
    def __init__(self, model_dir, use_cuda, profile_prefix=None):
        import onnxruntime as ort

        directory = Path(model_dir)
        model = directory / "inference.onnx"
        if not model.is_file():
            raise FileNotFoundError(f"Bundled ONNX detection model is missing: {model}")
        if use_cuda:
            ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA OCR requires the bundled onnxruntime-gpu package")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = min(8, os.cpu_count() or 1)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_prefix)
        providers = ["CPUExecutionProvider"]
        if use_cuda:
            providers.insert(0, ("CUDAExecutionProvider", {
                "device_id": 0,
                "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0",
                "arena_extend_strategy": "kSameAsRequested",
            }))
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        self.execution_provider = self.session.get_providers()[0]
        if use_cuda and self.execution_provider != "CUDAExecutionProvider":
            raise RuntimeError("ONNX CUDA initialization failed; refusing to silently report CPU OCR as GPU")
        self.session.disable_fallback()
        self.input_name = self.session.get_inputs()[0].name
        self.model_path = model

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddlex.inference.models.text_detection.processors import (
            DetResizeForTest, NormalizeImage, DBPostProcess,
        )
        with (directory / "inference.yml").open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        transform = {k: v for item in config["PreProcess"]["transform_ops"] for k, v in item.items()}
        resize_config = transform.get("DetResizeForTest") or {}
        self.resize = DetResizeForTest(
            limit_side_len=resize_config.get("resize_long", 960),
            limit_type=resize_config.get("limit_type", "max"),
            **resize_config,
        )
        self.normalize = NormalizeImage(**transform["NormalizeImage"])
        self.postprocess = DBPostProcess(**config["PostProcess"])
        print(f"Subtitle detection: ONNX Runtime {ort.__version__}, {self.execution_provider}, {directory.name}", flush=True)

    def predict(self, image):
        images, shapes = self.resize([image])
        normalized = self.normalize(images)
        tensor = np.ascontiguousarray(np.stack([img.transpose(2, 0, 1) for img in normalized]), dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: tensor})
        if not np.isfinite(outputs[0]).all():
            raise RuntimeError("Subtitle detection returned non-finite values")
        polygons, scores = self.postprocess(outputs, shapes)
        return [{"dt_polys": polygons[0], "dt_scores": scores[0]}]
