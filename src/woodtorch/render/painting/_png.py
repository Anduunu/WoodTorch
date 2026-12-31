from __future__ import annotations

import ctypes
import struct
import zlib

import torch
from torch import Tensor


def _png(pixels: Tensor) -> bytes:
    """An image with up to 256 colours, which keeps pencil texture small to store."""
    height, width, _ = pixels.shape
    coarse = ((pixels.reshape(-1, 3).long() + 4) // 8 * 8).clamp(max=255)
    keys = coarse[:, 0] << 16 | coarse[:, 1] << 8 | coarse[:, 2]
    found, index, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    colours = torch.stack((found >> 16, found >> 8 & 255, found & 255), -1)
    common = colours[counts.argsort(descending=True, stable=True)[:256]]
    nearest = torch.cdist(colours.float(), common.float()).argmin(1)
    # The true average of each group, so that rounding doesn't shift the colours.
    index = nearest[index]
    totals = torch.zeros(len(common), 3, dtype=torch.long)
    totals.index_add_(0, index, pixels.reshape(-1, 3).long())
    sizes = torch.bincount(index, minlength=len(common)).clamp(min=1)
    palette = (totals / sizes[:, None]).round().to(torch.uint8)

    rows = index.to(torch.uint8).view(height, width)
    rows = torch.cat((torch.zeros(height, 1, dtype=torch.uint8), rows), 1).contiguous()
    raw = ctypes.string_at(rows.data_ptr(), rows.numel())

    def chunk(kind: bytes, data: bytes) -> bytes:
        check = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", check)

    header = struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"PLTE", bytes(palette.flatten().tolist()))
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    )
