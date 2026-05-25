"""Matplotlib helpers shared by benchmark scripts."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Iterable, Sequence, Tuple


def try_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        return plt
    except ImportError as exc:
        return None


def require_matplotlib():
    plt = try_matplotlib()
    if plt is None:
        raise RuntimeError(
            "matplotlib is required for this benchmark plot. Use the ML4CFD "
            "environment or install matplotlib."
        )
    apply_publication_style(plt)
    return plt


def apply_publication_style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (6.0, 4.0),
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "lines.linewidth": 1.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
        }
    )


def save_line_plot(
    filename: Path | str,
    x: Sequence[float],
    series: Iterable[Tuple[str, Sequence[float]]],
    *,
    title: str,
    xlabel: str = "step",
    ylabel: str,
    yscale: str | None = None,
) -> Path:
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    series = [(label, list(y)) for label, y in series]
    plt = try_matplotlib()
    if plt is not None:
        apply_publication_style(plt)
        fig, ax = plt.subplots()
        for label, y in series:
            ax.plot(x, y, marker="o", markersize=3.5, label=label)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if yscale:
            ax.set_yscale(yscale)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(filename)
        plt.close(fig)
    else:
        _save_fallback_png(filename, list(x), series, yscale=yscale)
    return filename


def save_diagnostics_text(filename: Path | str, lines: Sequence[str]) -> Path:
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return filename


def _save_fallback_png(
    filename: Path,
    x: Sequence[float],
    series: Sequence[Tuple[str, Sequence[float]]],
    *,
    yscale: str | None,
) -> None:
    """Write a small dependency-free PNG when matplotlib is unavailable.

    This fallback intentionally keeps the benchmark workflow functional on
    minimal systems. Install matplotlib for labeled publication-quality plots.
    """

    width, height = 1000, 680
    left, right, top, bottom = 92, 40, 40, 82
    white = (255, 255, 255)
    axis = (30, 30, 30)
    grid = (220, 225, 230)
    colors = [
        (31, 119, 180),
        (214, 39, 40),
        (44, 160, 44),
        (148, 103, 189),
        (255, 127, 14),
    ]
    image = bytearray(white * (width * height))

    def finite(values):
        return [float(v) for v in values if math.isfinite(float(v))]

    xs = finite(x)
    ys = []
    for _, values in series:
        for value in values:
            value = float(value)
            if math.isfinite(value):
                if yscale == "log":
                    if value > 0.0:
                        ys.append(math.log10(value))
                else:
                    ys.append(value)
    if not xs or not ys:
        _write_png(filename, width, height, image)
        return

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmin -= 0.5
        xmax += 0.5
    if ymin == ymax:
        delta = 1.0 if ymin == 0.0 else abs(ymin) * 0.1
        ymin -= delta
        ymax += delta

    def px(x_value: float) -> int:
        return int(left + (x_value - xmin) / (xmax - xmin) * (width - left - right))

    def py(y_value: float) -> int:
        return int(height - bottom - (y_value - ymin) / (ymax - ymin) * (height - top - bottom))

    for k in range(6):
        gx = int(left + k * (width - left - right) / 5)
        gy = int(top + k * (height - top - bottom) / 5)
        _draw_line(image, width, height, gx, top, gx, height - bottom, grid)
        _draw_line(image, width, height, left, gy, width - right, gy, grid)
    _draw_line(image, width, height, left, top, left, height - bottom, axis)
    _draw_line(image, width, height, left, height - bottom, width - right, height - bottom, axis)

    for idx, (_, values) in enumerate(series):
        color = colors[idx % len(colors)]
        points = []
        for x_value, y_value in zip(x, values):
            y_value = float(y_value)
            if not math.isfinite(y_value):
                continue
            if yscale == "log":
                if y_value <= 0.0:
                    continue
                y_plot = math.log10(y_value)
            else:
                y_plot = y_value
            points.append((px(float(x_value)), py(y_plot)))
        for a, b in zip(points, points[1:]):
            _draw_line(image, width, height, a[0], a[1], b[0], b[1], color)
        for p in points:
            _draw_marker(image, width, height, p[0], p[1], color)

    _write_png(filename, width, height, image)


def _set_pixel(image: bytearray, width: int, height: int, x: int, y: int,
               color: Tuple[int, int, int]) -> None:
    if 0 <= x < width and 0 <= y < height:
        offset = 3 * (y * width + x)
        image[offset:offset + 3] = bytes(color)


def _draw_line(image: bytearray, width: int, height: int, x0: int, y0: int,
               x1: int, y1: int, color: Tuple[int, int, int]) -> None:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        _set_pixel(image, width, height, x0, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_marker(image: bytearray, width: int, height: int, x: int, y: int,
                 color: Tuple[int, int, int]) -> None:
    for yy in range(y - 3, y + 4):
        for xx in range(x - 3, x + 4):
            if (xx - x) * (xx - x) + (yy - y) * (yy - y) <= 9:
                _set_pixel(image, width, height, xx, yy, color)


def _write_png(filename: Path, width: int, height: int, image: bytearray) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = 3 * width
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(image[start:start + stride])
    data = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(bytes(raw), level=6)),
            chunk(b"IEND", b""),
        ]
    )
    filename.write_bytes(data)
