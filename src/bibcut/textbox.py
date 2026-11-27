"""Start numbers read from text boxes found by the PP-OCRv5 text detector (SPEC §6, step 6).

The band reader (`bibcut.ocr`) reads strips of the whole torso, so a strip that cuts through the
plate can read part of the number: "14" from 141, "1" from a sleeve or a logo. Here the detector
first finds lines of text in the torso crop, and the recognizer reads each line whole. Boxes are
axis-aligned: numbers on a rider's chest are close to upright, and it keeps post-processing to a
few numpy operations (no OpenCV, SPEC §9).

Post-processing follows PP-OCR's DB defaults: probability above 0.3 forms text regions, a region
needs a mean probability of 0.6, and its box grows by 1.5 times area over perimeter (the detector is
trained on shrunk text kernels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bibcut.ocr import PPOCR, resize

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
"""ImageNet statistics, applied to the BGR image in channel order (`inference.yml` of the
pinned export)."""

Box = tuple[int, int, int, int]
"""x0, y0, x1, y1 in crop pixels, exclusive ends."""


class BoxReader:
    """`NumberRecognizer` that reads only the text boxes the detector finds (CPU, deterministic)."""

    def __init__(
        self,
        detector: Path,
        recognizer: PPOCR,
        *,
        long_side: int = 640,
        threshold: float = 0.3,
        box_threshold: float = 0.6,
        unclip: float = 1.5,
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.use_deterministic_compute = True
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(detector), options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name
        self.recognizer = recognizer
        self.long_side = long_side
        self.threshold, self.box_threshold, self.unclip = threshold, box_threshold, unclip

    def params(self) -> dict[str, Any]:
        """Settings that change the output, for the read stage's cache key."""
        return {
            "long_side": self.long_side,
            "threshold": self.threshold,
            "box_threshold": self.box_threshold,
            "unclip": self.unclip,
        }

    def read(self, crop: npt.NDArray[np.uint8]) -> list[tuple[str, float]]:
        best: dict[str, float] = {}
        for x0, y0, x1, y1 in self.boxes(crop):
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            text, confidence = self.recognizer.recognize(crop[y0:y1, x0:x1])
            if 1 <= len(text) <= self.recognizer.max_digits and confidence > best.get(text, 0.0):
                best[text] = confidence
        return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))

    def boxes(self, crop: npt.NDArray[np.uint8]) -> list[Box]:
        x = det_input(crop, self.long_side)
        prob = np.asarray(self.session.run(None, {self.input: x})[0])[0, 0]
        return text_boxes(prob, crop.shape[:2], self.threshold, self.box_threshold, self.unclip)


def det_input(crop: npt.NDArray[np.uint8], long_side: int) -> npt.NDArray[np.float32]:
    """RGB crop → normalized BGR NCHW tensor, long side scaled to `long_side`, both sides
    rounded to multiples of 32 (the detector's stride)."""
    h, w = crop.shape[:2]
    s = long_side / max(h, w)
    nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
    # Rounded like an 8-bit resized image, which the reference pipeline feeds the detector.
    x = np.clip(np.rint(resize(crop, nh, nw)), 0, 255)[:, :, ::-1]
    x = (x / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def text_boxes(
    prob: npt.NDArray[np.float32],
    crop_shape: tuple[int, int],
    threshold: float,
    box_threshold: float,
    unclip: float,
) -> list[Box]:
    """Boxes of the text regions in a probability map, scaled to a crop of `crop_shape`."""
    h, w = crop_shape
    nh, nw = prob.shape
    found = []
    for (y0, y1, x0, x1), score in regions(prob, threshold):
        if score < box_threshold:
            continue
        bw, bh = x1 - x0, y1 - y0
        if min(bw, bh) < 3:
            continue
        d = bw * bh * unclip / (2 * (bw + bh))
        found.append((
            max(0, int((x0 - d) * w / nw)),
            max(0, int((y0 - d) * h / nh)),
            min(w, int((x1 + d) * w / nw)),
            min(h, int((y1 + d) * h / nh)),
        ))  # fmt: skip
    return found


def regions(
    prob: npt.NDArray[np.float32], threshold: float
) -> list[tuple[tuple[int, int, int, int], float]]:
    """4-connected regions of `prob > threshold`: ((y0, y1, x0, x1) with exclusive ends, mean
    probability inside the region), in raster order of each region's first pixel.

    Works on horizontal runs of pixels, so the Python loop is over runs, not pixels.
    """
    mask = prob > threshold
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    step = np.diff(padded, axis=1)
    rows, starts = np.nonzero(step == 1)
    _, ends = np.nonzero(step == -1)  # exclusive; same row order as the starts
    n = len(rows)
    if n == 0:
        return []

    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Runs of consecutive rows touch when their column ranges overlap (4-connectivity).
    row_start = np.searchsorted(rows, np.arange(h + 1))
    for r in range(1, h):
        a, a_end = row_start[r - 1], row_start[r]
        b, b_end = row_start[r], row_start[r + 1]
        while a < a_end and b < b_end:
            if starts[a] < ends[b] and starts[b] < ends[a]:
                ra, rb = root(a), root(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if ends[a] < ends[b]:
                a += 1
            else:
                b += 1

    roots = np.array([root(i) for i in range(n)])
    # Roots are each region's lowest run index, so this numbering is raster order.
    _, label = np.unique(roots, return_inverse=True)
    k = int(label.max()) + 1
    cumulative = np.zeros((h, w + 1), dtype=np.float64)
    np.cumsum(prob, axis=1, out=cumulative[:, 1:])
    sums = np.bincount(label, cumulative[rows, ends] - cumulative[rows, starts], k)
    sizes = np.bincount(label, ends - starts, k)
    y0 = np.full(k, h)
    y1 = np.zeros(k, dtype=np.int64)
    x0 = np.full(k, w)
    x1 = np.zeros(k, dtype=np.int64)
    np.minimum.at(y0, label, rows)
    np.maximum.at(y1, label, rows + 1)
    np.minimum.at(x0, label, starts)
    np.maximum.at(x1, label, ends)
    return [
        ((int(y0[i]), int(y1[i]), int(x0[i]), int(x1[i])), float(sums[i] / sizes[i]))
        for i in range(k)
    ]
