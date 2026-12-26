"""本地离线 OCR 安全扫描器（独立于 LLM，按真实画面文字一票否决高危点击）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OcrBox:
    """单条识别出的屏幕文本及其归一化包围盒 [0.0, 1.0]。"""

    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    def hits_point(
        self,
        nx: float,
        ny: float,
        pad_x: float = 0.035,
        pad_y: float = 0.035,
    ) -> bool:
        """判断归一化点击点 (nx, ny) 是否落在该文本块（含外扩安全边距）内。"""
        return (self.x1 - pad_x) <= nx <= (self.x2 + pad_x) and (
            self.y1 - pad_y
        ) <= ny <= (self.y2 + pad_y)


class ScreenOcrBackend(Protocol):
    """屏幕 OCR 后端协议，方便单测注入假识别结果。"""

    def scan(self, img: Image.Image) -> list[OcrBox]: ...


class RapidOcrBackend:
    """基于 rapidocr-onnxruntime 的纯 CPU 离线中文 OCR 后端。"""

    def __init__(self, max_side: int = 1280, min_score: float = 0.45) -> None:
        self.max_side = max_side
        self.min_score = min_score
        self._engine = None

    def _ensure_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

            self._engine = RapidOCR()
        return self._engine

    def scan(self, img: Image.Image) -> list[OcrBox]:
        engine = self._ensure_engine()
        rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > self.max_side:
            scale = self.max_side / float(longest)
            rgb = rgb.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.BILINEAR,
            )
        rw, rh = rgb.size
        arr = np.asarray(rgb)
        result, _ = engine(arr)
        if not result:
            return []

        boxes: list[OcrBox] = []
        for item in result:
            # rapidocr_onnxruntime 返回格式：[polygon_4pts, text, score]
            poly, text, score = item[0], str(item[1]), float(item[2])
            if score < self.min_score or not text.strip():
                continue
            xs = [float(pt[0]) / rw for pt in poly]
            ys = [float(pt[1]) / rh for pt in poly]
            boxes.append(
                OcrBox(
                    text=text.strip(),
                    score=score,
                    x1=max(0.0, min(xs)),
                    y1=max(0.0, min(ys)),
                    x2=min(1.0, max(xs)),
                    y2=min(1.0, max(ys)),
                )
            )
        return boxes
