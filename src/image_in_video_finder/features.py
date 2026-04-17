from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
C1 = 0.01**2
C2 = 0.03**2


@dataclass(slots=True)
class QueryFeatures:
    phash: np.uint64
    histogram: NDArray[np.float32]
    preview: NDArray[np.uint8]


def letterbox_gray(
    image: NDArray[np.uint8],
    size: int,
) -> NDArray[np.uint8]:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    height, width = gray.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("empty image")

    scale = min(size / width, size / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(gray, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - resized_height) // 2
    x_offset = (size - resized_width) // 2
    canvas[y_offset : y_offset + resized_height, x_offset : x_offset + resized_width] = resized
    return canvas


def compute_phash(image: NDArray[np.uint8]) -> np.uint64:
    normalized = letterbox_gray(image, 32)
    float_image = np.float32(normalized) / 255.0
    dct = cv2.dct(float_image)
    low_freq = dct[:8, :8]
    flattened = low_freq.flatten()
    median = np.median(flattened[1:])
    bits = flattened[1:] > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def compute_histogram(image: NDArray[np.uint8], bins: int) -> NDArray[np.float32]:
    gray = letterbox_gray(image, 128)
    histogram = cv2.calcHist([gray], [0], None, [bins], [0, 256]).flatten()
    total = float(histogram.sum())
    if total == 0:
        return np.zeros((bins,), dtype=np.float32)
    return (histogram / total).astype(np.float32)


def extract_query_features(image: NDArray[np.uint8], preview_size: int, bins: int) -> QueryFeatures:
    return QueryFeatures(
        phash=compute_phash(image),
        histogram=compute_histogram(image, bins),
        preview=letterbox_gray(image, preview_size),
    )


def hash_similarity_all(
    hashes: NDArray[np.uint64],
    query_hash: np.uint64,
) -> NDArray[np.float32]:
    xor_values = np.bitwise_xor(hashes, query_hash)
    bytes_view = xor_values.view(np.uint8).reshape(-1, 8)
    distances = BITCOUNT_LUT[bytes_view].sum(axis=1, dtype=np.uint16)
    similarities = 1.0 - (distances.astype(np.float32) / 63.0)
    return np.clip(similarities, 0.0, 1.0)


def histogram_similarity_all(
    histograms: NDArray[np.float32],
    query_histogram: NDArray[np.float32],
) -> NDArray[np.float32]:
    return np.minimum(histograms, query_histogram[None, :]).sum(axis=1, dtype=np.float32)


def ssim_similarity_all(
    previews: NDArray[np.uint8],
    query_preview: NDArray[np.uint8],
) -> NDArray[np.float32]:
    x = previews.astype(np.float32) / 255.0
    y = query_preview.astype(np.float32) / 255.0

    mu_x = x.mean(axis=(1, 2))
    mu_y = float(y.mean())
    sigma_x = ((x - mu_x[:, None, None]) ** 2).mean(axis=(1, 2))
    sigma_y = float(((y - mu_y) ** 2).mean())
    sigma_xy = ((x - mu_x[:, None, None]) * (y - mu_y)).mean(axis=(1, 2))

    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    similarities = numerator / (denominator + 1e-8)
    return np.clip(similarities.astype(np.float32), 0.0, 1.0)

