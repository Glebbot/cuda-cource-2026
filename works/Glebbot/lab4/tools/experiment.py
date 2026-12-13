import argparse
import math
import subprocess
from pathlib import Path


GRID = 4109


def points(indices):
    return [-math.pi + 2 * math.pi * i / (GRID - 1) for i in indices]


def write(path, lines):
    path.write_text("".join(line + "\n" for line in lines), encoding="ascii")


def run(exe, *args):
    subprocess.run([exe, *args], check=True)


def predict(exe, folder, name, xs):
    source, output = folder / f"{name}.x.txt", folder / f"{name}.pred.txt"
    write(source, (f"{x:.10g}" for x in xs))
    run(exe, "--input", source, "--output", output)
    ys = [float(line) for line in output.read_text(encoding="ascii").splitlines()]
    if len(ys) != len(xs) or not all(map(math.isfinite, ys)):
        raise ValueError(f"bad predictions for {name}")
    return ys


def mse(ref, pred):
    return math.fsum((y - p) ** 2 for y, p in zip(ref, pred)) / len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--validation-only", action="store_true")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    exe = args.submission.resolve()
    root = args.workdir.resolve()
    extra = []
    for key in ("batch", "steps", "lr", "seed"):
        if (value := getattr(args, key)) is not None:
            extra.extend((f"--{key}", str(value)))
    if extra and not args.validation_only:
        ap.error("final test must run the CLI with defaults; use --validation-only for tuning")

    trained, initial = root / "trained", root / "initial"
    trained.mkdir(parents=True, exist_ok=True)
    initial.mkdir(parents=True, exist_ok=True)
    splits = {"train": points(range(0, GRID, 4)), "validation": points(range(1, GRID, 4))}
    if not args.validation_only:
        splits["test"] = points(i for i in range(GRID) if i % 4 >= 2)
    train = root / "train.xy.txt"
    write(train, (f"{x:.10g} {math.sin(x):.10g}" for x in splits["train"]))
    mean_y = math.fsum(map(math.sin, splits["train"])) / len(splits["train"])
    run(exe, "--mode", "train", "--input", train, "--output", trained / "model.ckpt", *extra)
    init_options = ["--seed", str(args.seed)] if args.seed is not None else []
    run(
        exe,
        "--mode",
        "train",
        "--input",
        train,
        "--output",
        initial / "model.ckpt",
        "--steps",
        "0",
        *init_options,
    )
    for name, xs in splits.items():
        truth = list(map(math.sin, xs))
        pred = predict(exe, trained, name, xs)
        untrained = predict(exe, initial, name, xs)
        trained_mse = mse(truth, pred)
        baseline = mse(truth, [mean_y] * len(xs))
        print(
            f"{name:10s} n={len(xs)} trained={trained_mse:.8g} "
            f"untrained={mse(truth, untrained):.8g} constant={baseline:.8g}"
        )
        if name == "test":
            target = 0.20 * baseline
            print(f"Threshold: {target:.8g}; model/baseline: {trained_mse / baseline:.3%}")
            print("       x       sin(x)   prediction")
            for i in (0, len(xs) // 4, len(xs) // 2, 3 * len(xs) // 4, len(xs) - 1):
                print(f"{xs[i]:9.5f} {truth[i]:11.6f} {pred[i]:12.6f}")
            if trained_mse > target:
                raise SystemExit("Default run did not meet the MSE threshold")


if __name__ == "__main__":
    main()
