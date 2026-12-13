import argparse
import math
import subprocess
import tempfile
from pathlib import Path


def run(exe, *args, status=0):
    p = subprocess.run([exe, *args], capture_output=True, text=True, check=False)
    if p.returncode != status:
        raise RuntimeError(
            f"{args}: expected exit {status}, got {p.returncode}\n{p.stdout}{p.stderr}"
        )
    return p.stdout


def check_reference(probe):
    import torch  # Only the reference uses a training framework.

    report = subprocess.run([probe], text=True, stdout=subprocess.PIPE, check=True).stdout
    rows = {
        key: torch.tensor([float(v) for v in values], dtype=torch.float64)
        for key, *values in map(str.split, report.splitlines())
    }
    p = rows["params"].clone().requires_grad_()
    x, y = rows["x"], rows["y"]
    hidden = torch.tanh(x[:, None] * p[:16] + p[16:32])
    pred = hidden @ p[32:48] + p[48]
    loss = torch.nn.functional.mse_loss(pred, y)
    loss.backward()
    assert p.grad[:32].abs().max() > 1e-4, "fixture has no useful hidden-layer gradient"
    with torch.no_grad():
        after = p - rows["lr"][0] * p.grad
    for key, expected in (
        ("pred", pred),
        ("loss", loss.reshape(1)),
        ("grad", p.grad),
        ("after", after),
    ):
        torch.testing.assert_close(rows[key], expected, atol=3e-6, rtol=2e-5, msg=key)
    print("PyTorch: forward, loss, all gradients and post-SGD weights verified")


def check_cli(exe):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        train, test = root / "train.txt", root / "test.txt"
        weights, pred, explicit = root / "model.ckpt", root / "pred.txt", root / "explicit.txt"
        points = [(-2, 0), (-1, 0.25), (0, 0.5), (1, 0.75), (2, 1)]
        train.write_text("".join(f"{x} {y}\n" for x, y in points), encoding="ascii")
        test.write_text("".join(f"{x}\n" for x, _ in points), encoding="ascii")
        run(exe, "--help")
        run(exe, "--input", test, "--output", pred, status=2)  # No checkpoint.
        for malformed in (b"", b"not a checkpoint"):
            weights.write_bytes(malformed)
            run(exe, "--input", test, "--output", pred, status=2)
        run(exe, "--mode", "train", "--input", test, "--output", weights, status=2)
        run(
            exe,
            "--mode",
            "train",
            "--input",
            train,
            "--output",
            weights,
            "--batch",
            "3",
            "--steps",
            "3000",
        )
        train.unlink()  # eval must be independent of training data.
        before = weights.read_bytes()
        assert 0 < len(before) <= 1024**2
        run(exe, "--input", test, "--output", pred)
        run(exe, "--mode", "eval", "--input", test, "--output", explicit)
        assert pred.read_bytes() == explicit.read_bytes()
        run(exe, "--input", test, "--output", weights, status=2)
        assert weights.read_bytes() == before
        run(exe, "--input", test, "--output", root / "absent" / "pred.txt", status=1)
        result = [float(line) for line in pred.read_text(encoding="ascii").splitlines()]
        assert len(result) == len(points) and all(map(math.isfinite, result))
        mse = sum((p - y) ** 2 for p, (_, y) in zip(result, points)) / len(points)
        print(f"CLI and non-sin tiny-set overfit: MSE={mse:.8g}")
        assert mse < 1e-3, f"tiny-set overfit failed: {mse}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("probe", type=Path)
    args = ap.parse_args()
    check_reference(args.probe.resolve())
    check_cli(args.submission.resolve())


if __name__ == "__main__":
    main()
