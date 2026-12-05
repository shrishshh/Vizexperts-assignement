"""Pretrained DINOv2 patch embeddings (used as-is, no training)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class Embedder:
    def __init__(self, model_name: str, grid: int):
        import torch
        from transformers import AutoModel

        self.torch, self.grid = torch, grid
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = AutoModel.from_pretrained(model_name).eval().to(self.device)

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """BGR square crops -> (n, grid*grid, dim) L2-normalised patch features."""
        side = self.grid * 14
        x = []
        for c in crops:
            interp = cv2.INTER_AREA if c.shape[0] > side else cv2.INTER_CUBIC
            rgb = cv2.resize(c, (side, side), interpolation=interp)[..., ::-1].astype(np.float32) / 255
            x.append(((rgb - _MEAN) / _STD).transpose(2, 0, 1))
        with self.torch.inference_mode():
            t = self.torch.from_numpy(np.ascontiguousarray(np.stack(x))).to(self.device)
            f = self.net(t).last_hidden_state[:, -self.grid ** 2:].cpu().numpy()
        return f / np.linalg.norm(f, axis=-1, keepdims=True)


@lru_cache(maxsize=2)
def get_embedder(model_name: str, grid: int) -> Embedder:
    return Embedder(model_name, grid)
