"""Проверка Sobel против независимого эталона SciPy (NumPy, Pillow, SciPy).

Запуск из каталога лабораторной после сборки:
    python3 tests/check.py build/submission [--photo /path/to/photo.png]
Без --photo используется data/shtuchka.png из этой лабораторной; сеть не нужна.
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

DEFAULT_PHOTO = Path(__file__).resolve().parents[1] / "data/shtuchka.png"
TOLERANCE = 5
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
    # Straddle tile corners and four-pixel boundaries; the final tiles are partial.
    impulses = np.zeros((67, 641), dtype=np.uint8)
    for y in (8, 16, 32, 64):
        for x in (4, 32, 64, 128):
            impulses[y - 1, x - 1] = 45
            impulses[y, x] = 70
    yield "tile impulses", impulses
    for height, width in [(1, 1), (1, 7), (7, 1), (2, 9), (9, 2), (3, 5), (65, 129)]:
        yield "random gray", rng.integers(0, 256, (height, width), dtype=np.uint8)
    # Exact and partial tiles, plus all row-stride residues modulo four.
    for height, width in [
        (31, 31),
        (32, 32),
        (33, 33),
        (34, 34),
        (63, 63),
        (64, 64),
        (65, 65),
        (63, 127),
        (64, 128),
        (65, 129),
    ]:
        yield "tile boundary", rng.integers(0, 64, (height, width), dtype=np.uint8)
    # Небольшой контраст: насыщение модуля не скрывает ошибки перевода RGB.
    yield "thin gray", rng.integers(0, 64, (67, 3), dtype=np.uint8)
    yield "low-contrast RGB", rng.integers(0, 64, (67, 641, 3), dtype=np.uint8)
    yield "photo RGB", photo
    yield "photo gray", to_gray(photo)


def run(binary: Path, *args: Path | str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(binary), *map(str, args)],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
    )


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
    binary: Path,
    inp: Path,
    out: Path,
    expected: np.ndarray,
    name: str,
    mode: str | None,
    baseline: np.ndarray | None = None,
) -> np.ndarray | None:
    height, width = expected.shape
    label = f"{name:<17} {width:>4}x{height:<4} mode={mode or 'default':<7}"
    if mode is None:
        proc = run(binary, "--input", inp.name, "--output", out.name, cwd=inp.parent)
    else:
        proc = run(binary, "--input", inp, "--output", out, "--mode", mode)
    if proc.returncode != 0:
        error = proc.stderr.decode(errors="replace").strip()
        print(f"FAIL {label} exit={proc.returncode}: {error}")
        return None
    try:
        got = read_output(out, expected.shape)
    except (OSError, ValueError) as exc:
        print(f"FAIL {label} output: {exc}")
        return None

    diff = np.abs(got.astype(np.int16) - expected.astype(np.int16))
    differing = np.count_nonzero(diff)
    border_bad = differing - np.count_nonzero(diff[1:-1, 1:-1])
    over_tol = np.count_nonzero(diff > TOLERANCE)
    changed = np.count_nonzero(got != baseline) if baseline is not None else 0
    ok = not (border_bad or over_tol or changed)
    status = "OK  " if ok else "FAIL"
    print(
        f"{status} {label} PNG=gray8 max_err={diff.max()} differing={differing} "
        f"over_tol={over_tol} border_nonzero={border_bad} different_from_global={changed}"
    )
    return got if ok else None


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
        ("unknown flag", [*io, "--unknown", "value"], 2),
        ("help with arguments", ["--help", *io], 2),
        ("missing input value", ["--output", out, "--input"], 2),
        ("missing output value", ["--input", valid, "--output"], 2),
        ("duplicate input", [*io, "--input", valid], 2),
        ("duplicate output", [*io, "--output", out], 2),
        ("duplicate mode", [*io, "--mode", "global", "--mode", "shared"], 2),
        ("nonexistent input", ["--input", folder / "missing.png", "--output", out], 2),
        ("output is a directory", ["--input", valid, "--output", folder], 1),
    ]
    cases.extend((p.name, ["--input", p, "--output", out], 2) for p in bad_pngs(folder))
    ok = True
    for name, args, expected in cases:
        proc = run(binary, *args)
        if name == "help":
            tokens = (
                b"--input",
                b"--output",
                b"--mode",
                b"global",
                b"shared",
                b"png",
            )
            missing = [token.decode() for token in tokens if token not in proc.stdout.lower()]
            detail = f"missing help terms: {', '.join(missing)}" if missing else ""
        else:
            detail = "missing stderr diagnostic" if not proc.stderr.strip() else ""
        match = proc.returncode == expected and not detail
        status = "OK  " if match else "FAIL"
        print(f"{status} {name:<22} exit={proc.returncode} expected={expected} {detail}".rstrip())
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
            modes = ("global", "shared", None) if name == "photo RGB" else ("global", "shared")
            baseline = None
            passed = True
            labels = []
            for mode in modes:
                label = mode or "default"
                labels.append(label)
                out = folder / f"output_{index}_{label}.png"
                got = check_image(binary, inp, out, expected, name, mode, baseline)
                if mode == "global":
                    baseline = got
                passed &= got is not None
            if passed:
                height, width = expected.shape
                print(f"OK   {name} {width}x{height}: {', '.join(labels)}")
            ok &= passed
        ok &= check_cli(binary, folder, folder / "input_0.png")
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
