"""Depth-supported subsets of an image-bound semantic placement region."""

from __future__ import annotations
import numpy as np


class PlacementRegionRejected(ValueError):
    pass


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def supported_box(depth, box, minimum_fraction):
    x, y, w, h = box
    if not (0 <= x < x + w <= depth.shape[1] and 0 <= y < y + h <= depth.shape[0]):
        raise PlacementRegionRejected("放置框超出当前图像")
    valid = np.isfinite(depth[y : y + h, x : x + w]) & (depth[y : y + h, x : x + w] > 0)
    if valid.mean() >= minimum_fraction:
        return list(box)
    candidates = []
    # Try both axes first so an invalid border on one axis does not suppress
    # otherwise useful rows/columns. Never extend beyond the semantic region.
    for transpose in (False, True):
        mask = valid.T if transpose else valid
        for a, b in runs(mask.mean(axis=0) >= minimum_fraction):
            strip = mask[:, a:b]
            for c, d in runs(strip.mean(axis=1) >= minimum_fraction):
                patch = strip[c:d]
                if patch.size and patch.mean() >= minimum_fraction:
                    local = [c, a, d - c, b - a] if transpose else [a, c, b - a, d - c]
                    candidates.append([x + local[0], y + local[1], local[2], local[3]])
    if not candidates:
        raise PlacementRegionRejected("指定区域没有连续且深度完整的空位")
    return [int(v) for v in max(candidates, key=lambda b: b[2] * b[3])]


def depth_hint(depth, minimum_fraction):
    columns = runs((depth > 0).mean(axis=0) >= minimum_fraction)
    return (
        "整幅图中深度有效率达标的列区间（右端不包含）为："
        + str(columns)
        + "。这仅表示深度覆盖，不表示空闲或可达；仍须按用户描述选择空桌面。"
    )
