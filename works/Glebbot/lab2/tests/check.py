"""Проверка корректности submission против эталона NumPy в FP64.

Запуск из каталога лабораторной после сборки:
    python3 tests/check.py [--binary build/submission]
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 2026
MODES = ["naive", "tiled"]
U32 = 2.0**-24  # единичная ошибка округления FP32
U64 = 2.0**-53  # единичная ошибка округления FP64

# (M, K, N): меньше тайла, кратные тайлу 16 и 32, неполные тайлы, K = 1, вытянутые матрицы.
RANDOM_SIZES = [
    (1, 1, 1),
    (3, 5, 7),
    (16, 16, 16),
    (32, 32, 32),
    (17, 33, 15),
    (127, 65, 257),
    (64, 1, 64),
    (1, 1000, 1),
    (1000, 3, 37),
    (257, 513, 129),
    (512, 512, 512),
]
# Целые значения: все произведения и частичные суммы точно представимы в FP32,
# поэтому результат должен совпасть с эталоном точно.
EXACT_SIZES = [(127, 65, 257), (33, 100, 17)]


def gamma(q: int, u: float) -> float:
    return q * u / (1 - q * u)


def tolerance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Допуск из задания: gamma(2K) * S_ij, S_ij = sum_k |A_ik * B_kj|.

    Эталон C и сумма S считаются в FP64 и сами ошибаются не больше чем на gamma_64(K) * S:
    эта ошибка эталона добавлена к порогу, S увеличена на свою относительную ошибку,
    а итог округлён вверх до следующего FP64.
    """
    k = a.shape[1]
    s = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
    tol = (gamma(2 * k, U32) + gamma(k, U64)) * s * (1 + gamma(k, U64))
    return np.nextafter(tol, np.inf)


def write_input(path: Path, a: np.ndarray, b: np.ndarray) -> None:
    m, k = a.shape
    n = b.shape[1]
    with path.open("w") as f:
        f.write(f"{m} {k} {n}\n")
        if a.size:
            np.savetxt(f, a, fmt="%.9g")
        if b.size:
            np.savetxt(f, b, fmt="%.9g")


def read_output(path: Path) -> tuple[tuple[int, int], np.ndarray]:
    tokens = path.read_text().split()
    m, n = int(tokens[0]), int(tokens[1])
    values = np.array(tokens[2:], dtype=np.float32)
    if values.size != m * n:
        raise ValueError(f"expected {m * n} values, got {values.size}")
    return (m, n), values.reshape(m, n)


def run(binary: Path, inp: Path, out: Path, mode: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(binary), "--input", str(inp), "--output", str(out), "--mode", mode],
        capture_output=True,
        text=True,
    )


def check_case(binary: Path, workdir: Path, a: np.ndarray, b: np.ndarray, mode: str) -> bool:
    m, k = a.shape
    n = b.shape[1]
    exact = np.issubdtype(a.dtype, np.integer)
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    inp = workdir / f"in_{m}_{k}_{n}.txt"
    out = workdir / f"out_{m}_{k}_{n}_{mode}.txt"
    write_input(inp, a32, b32)
    proc = run(binary, inp, out, mode)
    name = f"{m}x{k} * {k}x{n}"
    if proc.returncode != 0:
        print(f"FAIL {name:<22} mode={mode:<6} exit {proc.returncode}: {proc.stderr.strip()}")
        return False
    shape, got = read_output(out)
    ref = a32.astype(np.float64) @ b32.astype(np.float64)
    tol = np.zeros_like(ref) if exact else tolerance(a32, b32)
    err = np.abs(got.astype(np.float64) - ref)
    ok = shape == (m, n) and bool(np.all(np.isfinite(got))) and bool(np.all(err <= tol))
    max_err = float(err.max()) if err.size else 0.0
    nonzero = tol > 0
    ratio = float((err[nonzero] / tol[nonzero]).max()) if nonzero.any() else 0.0
    kind = "exact" if exact else f"max_abs_err={max_err:.3e} err/tol={ratio:.4f}"
    print(f"{'OK  ' if ok else 'FAIL'} {name:<22} mode={mode:<6} {kind}")
    return ok


def check_example(binary: Path, workdir: Path, mode: str) -> bool:
    """Пример из задания: data/example.txt должен дать data/example_expected.txt."""
    out = workdir / f"example_{mode}.txt"
    proc = run(binary, DATA / "example.txt", out, mode)
    ok = proc.returncode == 0
    if ok:
        ok = out.read_text().split() == (DATA / "example_expected.txt").read_text().split()
    print(f"{'OK  ' if ok else 'FAIL'} {'example':<22} mode={mode:<6} exit={proc.returncode}")
    return ok


def check_zero(binary: Path, workdir: Path, m: int, k: int, n: int, mode: str) -> bool:
    """Нулевые размеры: код 0, заголовок "M N"; при K = 0 матрица C нулевая."""
    a = np.ones((m, k), dtype=np.float32)
    b = np.ones((k, n), dtype=np.float32)
    inp = workdir / f"zero_{m}_{k}_{n}.txt"
    out = workdir / f"zero_{m}_{k}_{n}_{mode}.txt"
    write_input(inp, a, b)
    proc = run(binary, inp, out, mode)
    ok = proc.returncode == 0
    if ok:
        shape, got = read_output(out)
        ok = shape == (m, n) and bool(np.all(got == 0))
    print(f"{'OK  ' if ok else 'FAIL'} {f'zero M={m} K={k} N={n}':<22} mode={mode:<6}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("build/submission"))
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for mode in MODES:
            ok &= check_example(args.binary, workdir, mode)
            for m, k, n in [(0, 3, 2), (2, 3, 0), (2, 0, 3)]:
                ok &= check_zero(args.binary, workdir, m, k, n, mode)
        for m, k, n in RANDOM_SIZES:
            a = rng.uniform(-1, 1, (m, k)).astype(np.float32)
            b = rng.uniform(-1, 1, (k, n)).astype(np.float32)
            for mode in MODES:
                ok &= check_case(args.binary, workdir, a, b, mode)
        for m, k, n in EXACT_SIZES:
            a = rng.integers(-8, 9, (m, k))
            b = rng.integers(-8, 9, (k, n))
            for mode in MODES:
                ok &= check_case(args.binary, workdir, a, b, mode)
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
