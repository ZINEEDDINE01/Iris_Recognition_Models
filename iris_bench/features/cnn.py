"""Frozen ImageNet CNN feature extractors (Keras / TensorFlow CPU) with analytic MAC counting.

Grayscale is replicated to 3 channels. `pool='flat'` flattens the last conv map (published VGG16 branch, 2048-d at
64x64); `pool='gap'` global-average-pools it (512-d VGG16). ResNet-18 has no offline Keras weights -> unsupported.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

from .base import Extractor

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
log = logging.getLogger(__name__)
ARCHS = ("vgg16", "resnet50", "resnet152", "mobilenetv2", "efficientnetb0")


def set_tf_threads(n: Optional[int]) -> None:
    """Must be called before the first TF op. n=None keeps TF defaults."""
    import tensorflow as tf
    if n:
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(1 if n == 1 else n)


def _build(arch: str, size: int, pool: str, weights: Optional[str]):
    import keras
    from keras import applications as A
    kw = dict(include_top=False, weights=weights, input_shape=(size, size, 3))
    table = {"vgg16": (A.VGG16, A.vgg16.preprocess_input), "resnet50": (A.ResNet50, A.resnet.preprocess_input),
             "resnet152": (A.ResNet152, A.resnet.preprocess_input),
             "mobilenetv2": (A.MobileNetV2, A.mobilenet_v2.preprocess_input),
             "efficientnetb0": (A.EfficientNetB0, A.efficientnet.preprocess_input)}
    if arch not in table:
        raise ValueError(f"unsupported arch {arch!r}; available offline: {ARCHS} (ResNet-18 has no Keras weights)")
    ctor, pp = table[arch]
    base = ctor(**kw)
    out = base.output
    out = keras.layers.GlobalAveragePooling2D()(out) if pool == "gap" else keras.layers.Flatten()(out)
    return keras.Model(base.input, out), pp


def count_macs(model) -> int:
    """Analytic multiply-accumulates of Conv2D / DepthwiseConv2D / SeparableConv2D / Dense layers (batch 1)."""
    import keras
    total = 0
    for l in model.layers:
        try:
            oshape = l.output.shape
        except Exception:
            continue
        if isinstance(l, keras.layers.DepthwiseConv2D):
            k = l.kernel_size[0] * l.kernel_size[1]
            total += int(oshape[1] * oshape[2] * k * l.input.shape[-1] * l.depth_multiplier)
        elif isinstance(l, keras.layers.SeparableConv2D):
            k = l.kernel_size[0] * l.kernel_size[1]
            cin = l.input.shape[-1]
            total += int(oshape[1] * oshape[2] * (k * cin + cin * l.filters))
        elif isinstance(l, keras.layers.Conv2D):
            k = l.kernel_size[0] * l.kernel_size[1]
            total += int(oshape[1] * oshape[2] * k * (l.input.shape[-1] // l.groups) * l.filters)
        elif isinstance(l, keras.layers.Dense):
            total += int(l.input.shape[-1] * l.units)
    return total


class CNNExtractor(Extractor):
    kind = "cnn"

    def __init__(self, img_size: int = 64, arch: str = "vgg16", pool: str = "gap", weights: Optional[str] = "imagenet", **_):
        self.arch, self.pool, self.img_size = arch, pool, img_size
        self.model, self._pp = _build(arch, img_size, pool, weights)
        self.dim = int(self.model.output_shape[-1])
        import tensorflow as tf
        spec = tf.TensorSpec([None, img_size, img_size, 3], tf.float32)
        self._fn = tf.function(lambda x: self.model(x, training=False), input_signature=[spec])

    def describe(self) -> str:
        return f"frozen ImageNet {self.arch} @ {self.img_size}x{self.img_size}, {self.pool} ({self.dim}-d), {self.n_params()/1e6:.2f} M params"

    def _prep(self, imgs: np.ndarray) -> np.ndarray:
        x = np.repeat(imgs[..., None].astype(np.float32), 3, axis=-1)       # (n,S,S,3) in 0..255
        return self._pp(x)

    def extract(self, img: np.ndarray) -> np.ndarray:
        return np.asarray(self._fn(self._prep(img[None])))[0].astype(np.float32)

    def extract_batch(self, imgs: np.ndarray, batch_size: int = 32) -> np.ndarray:
        out = [np.asarray(self._fn(self._prep(imgs[i:i + batch_size]))) for i in range(0, len(imgs), batch_size)]
        return np.concatenate(out).astype(np.float32)

    def n_params(self) -> int:
        return int(self.model.count_params())

    def macs(self) -> Optional[int]:
        return count_macs(self.model)
