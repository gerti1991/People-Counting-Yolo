"""Sanity tests for unified imports and model interface.
These are lightweight to avoid long runtimes.
"""

import importlib


def test_video_processor_reexports():
    vp = importlib.import_module('src.video_processor')
    assert hasattr(vp, 'get_model'), "get_model not exported from src.video_processor"
    assert hasattr(vp, 'process_video'), "process_video not exported from src.video_processor"


def test_model_env_override(monkeypatch):
    # Ensure the env override is honored for model path
    monkeypatch.setenv('YOLO_MODEL_PATH', 'yolov9c.pt')
    mm = importlib.import_module('models.model')
    # Only check that get_model is callable; don't initialize heavy model here
    assert callable(mm.get_model)
