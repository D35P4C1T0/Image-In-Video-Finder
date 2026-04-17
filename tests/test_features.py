from __future__ import annotations

import numpy as np

from image_in_video_finder.features import letterbox_gray


def test_letterbox_gray_returns_fixed_square() -> None:
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    image[20:70, 30:130] = (255, 180, 40)

    normalized = letterbox_gray(image, 24)

    assert normalized.shape == (24, 24)
    assert normalized.dtype == np.uint8
    assert int(normalized.sum()) > 0

