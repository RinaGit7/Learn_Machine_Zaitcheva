"""Оценка признака person отдельным детектором YOLOX-Nano (COCO)."""
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DETECTOR_PATH = Path(__file__).with_name("person_yolox_nano.onnx")
DETECTOR_SIZE = 224
PERSON_THRESHOLD = 0.50
DETECTOR_BATCH = 32


class PersonDetector:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(DETECTOR_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def scores(self, images):
        size = DETECTOR_SIZE
        batch = np.full((len(images), 3, size, size), 114, dtype=np.float32)
        for i, contents in enumerate(images):
            with Image.open(BytesIO(contents)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                scale = size / max(image.size)
                width, height = (max(1, int(length * scale)) for length in image.size)
                image = image.resize((width, height), Image.Resampling.BILINEAR)
                # Оригинальный YOLOX принимает BGR, значения пикселей 0–255.
                pixels = np.asarray(image)[:, :, ::-1].transpose(2, 0, 1)
                batch[i, :, :height, :width] = pixels
        return self.session.run(["person_score"], {"images": batch})[0]
