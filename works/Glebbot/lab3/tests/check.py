"""Проверка Sobel против независимого эталона SciPy (NumPy, Pillow, SciPy).

Запуск из каталога лабораторной после сборки:
    python3 tests/check.py build/submission [--photo /path/to/photo.png]
Без --photo используется фото из материалов курса; сеть не нужна.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[4]
DEFAULT_PHOTO = REPO / "works/Ovoshchko/lab3/data/mont-mercou-700x300.png"
TOLERANCE = 5
MODES = ("global", "shared")
KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
KY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
PNG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"


def to_gray(pixels: np.ndarray) -> np.ndarray:
    if pixels.ndim == 2:
        return pixels
    r, g, b = pixels.astype(np.int32).transpose(2, 0, 1)
    return ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)


def reference(pixels: np.ndarray) -> np.ndarray:
    gray = to_gray(pixels).astype(np.int32)
    result = np.zeros(gray.shape, dtype=np.uint8)
    if min(gray.shape) >= 3:
        gx = ndimage.correlate(gray, KX, mode="constant")
        gy = ndimage.correlate(gray, KY, mode="constant")
        magnitude = np.floor(np.sqrt(gx * gx + gy * gy) + 0.5)
        result[1:-1, 1:-1] = np.minimum(magnitude[1:-1, 1:-1], 255)
    return result


def test_images(photo: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(2026)
    yield "example", np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8)
    yield "constant", np.full((32, 64), 77, dtype=np.uint8)
    step = np.zeros((29, 65), dtype=np.uint8)
    step[:, 32:] = 255
    yield "vertical step", step
    yield "horizontal step", step.T
    yield "ramp", np.tile(np.arange(67, dtype=np.uint8) * 2, (31, 1))
    for height, width in [(1, 1), (1, 7), (7, 1), (2, 9), (9, 2), (3, 5), (65, 129)]:
        yield "random gray", rng.integers(0, 256, (height, width), dtype=np.uint8)
    # Небольшой контраст: насыщение модуля не скрывает ошибки перевода RGB.
    yield "low-contrast RGB", rng.integers(0, 64, (37, 71, 3), dtype=np.uint8)
    yield "photo RGB", photo
    yield "photo gray", to_gray(photo)


def run(binary: Path, *args: Path | str) -> subprocess.CompletedProcess:
    return subprocess.run([str(binary), *map(str, args)], capture_output=True)


def read_output(path: Path, shape: tuple[int, int]) -> np.ndarray:
    # Pillow может декодировать PNG меньшей битности в режим L: проверяем и IHDR.
    with path.open("rb") as f:
        header = f.read(26)
    if len(header) != 26 or header[:16] != PNG_IHDR:
        raise ValueError("missing PNG IHDR")
    width, height, depth, color_type = struct.unpack(">IIBB", header[16:])
    if (height, width) != shape or (depth, color_type) != (8, 0):
        raise ValueError(
            f"unexpected IHDR: {width}x{height}, depth={depth}, color_type={color_type}"
        )
    with Image.open(path) as image:
        if image.mode != "L" or "transparency" in image.info:
            raise ValueError("output must be grayscale without transparency")
        return np.array(image)


def check_image(
    binary: Path, inp: Path, out: Path, expected: np.ndarray, name: str, mode: str | None
) -> bool:
    height, width = expected.shape
    label = f"{name:<17} {width:>4}x{height:<4} mode={mode or 'default':<7}"
    extra = ("--mode", mode) if mode is not None else ()
    proc = run(binary, "--input", inp, "--output", out, *extra)
    if proc.returncode != 0:
        error = proc.stderr.decode(errors="replace").strip()
        print(f"FAIL {label} exit={proc.returncode}: {error}")
        return False
    try:
        got = read_output(out, expected.shape)
    except (OSError, ValueError) as exc:
        print(f"FAIL {label} output: {exc}")
        return False

    diff = np.abs(got.astype(np.int16) - expected.astype(np.int16))
    differing = np.count_nonzero(diff)
    border_bad = differing - np.count_nonzero(diff[1:-1, 1:-1])
    over_tol = np.count_nonzero(diff > TOLERANCE)
    ok = border_bad == 0 and over_tol == 0
    print(
        f"{'OK  ' if ok else 'FAIL'} {label} PNG=gray8 max_err={diff.max():3} "
        f"differing={differing:6} over_tol={over_tol:5} border_nonzero={border_bad}"
    )
    return ok


def bad_pngs(folder: Path) -> Iterator[Path]:
    for name, mode, color in [
        ("rgba", "RGBA", (10, 20, 30, 255)),
        ("gray_alpha", "LA", (10, 255)),
        ("gray1", "1", 1),
    ]:
        path = folder / f"{name}.png"
        Image.new(mode, (4, 4), color).save(path)
        yield path
    palette = Image.new("P", (4, 4))
    palette.putpalette([value for value in range(256) for _ in range(3)])
    path = folder / "palette.png"
    palette.save(path)
    yield path
    path = folder / "gray16.png"
    Image.fromarray(np.full((4, 4), 256, dtype=np.uint16)).save(path)
    yield path
    for name, mode, key in [("gray_trns", "L", 0), ("rgb_trns", "RGB", (0, 0, 0))]:
        path = folder / f"{name}.png"
        Image.new(mode, (4, 4)).save(path, transparency=key)
        yield path
    path = folder / "not_png.png"
    path.write_bytes(b"not a PNG")
    yield path
    path = folder / "truncated.png"
    path.write_bytes(PNG_IHDR)
    yield path


def check_cli(binary: Path, folder: Path, valid: Path) -> bool:
    out = folder / "cli_out.png"
    io = ["--input", valid, "--output", out]
    cases = [
        ("help", ["--help"], 0),
        ("no arguments", [], 2),
        ("missing --input", ["--output", out], 2),
        ("missing --output", ["--input", valid], 2),
        ("missing --mode value", [*io, "--mode"], 2),
        ("unknown mode", [*io, "--mode", "fast"], 2),
        ("unknown flag", [*io, "--unknown"], 2),
        ("nonexistent input", ["--input", folder / "missing.png", "--output", out], 2),
        ("output is a directory", ["--input", valid, "--output", folder], 1),
    ]
    cases.extend((p.name, ["--input", p, "--output", out], 2) for p in bad_pngs(folder))
    ok = True
    for name, args, expected in cases:
        proc = run(binary, *args)
        match = proc.returncode == expected
        status = "OK  " if match else "FAIL"
        print(f"{status} {name:<22} exit={proc.returncode} expected={expected}")
        ok &= match
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Check submission against a SciPy Sobel reference")
    parser.add_argument("binary", type=Path, help="path to the submission executable")
    parser.add_argument("--photo", type=Path, default=DEFAULT_PHOTO, help="override the photo")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"executable not found: {binary}")
    try:
        with Image.open(args.photo) as image:
            photo = np.array(image.convert("RGB"))
    except OSError as exc:
        parser.error(f"cannot open photo {args.photo}: {exc}")

    print(f"Photo: {args.photo}; interior tolerance: {TOLERANCE}; border tolerance: 0")
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for index, (name, pixels) in enumerate(test_images(photo)):
            inp = folder / f"input_{index}.png"
            Image.fromarray(pixels).save(inp)
            expected = reference(pixels)
            modes = (*MODES, None) if name == "photo RGB" else MODES
            for mode in modes:
                out = folder / f"output_{index}_{mode or 'default'}.png"
                ok &= check_image(binary, inp, out, expected, name, mode)
        ok &= check_cli(binary, folder, folder / "input_0.png")
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
