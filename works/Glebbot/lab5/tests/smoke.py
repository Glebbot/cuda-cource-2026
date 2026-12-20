"""Exercise the Linux/WSL CLI on local synthetic files without dataset downloads."""

import argparse
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


RECORD_SIZE = 3074
CLASSES = (3, 17, 58, 91)


def make_data(path, per_class, seed):
    rng = random.Random(seed)
    labels = list(CLASSES) * per_class
    rng.shuffle(labels)
    levels = ((240, 20, 20), (20, 240, 20), (20, 20, 240), (235, 235, 235))
    with path.open("wb") as output:
        for label in labels:
            index = CLASSES.index(label)
            pixels = bytes(
                level + rng.randint(-15, 15) for level in levels[index] for _ in range(1024)
            )
            output.write(bytes((index, label)) + pixels)
    return labels


def invoke(binary, *args, expected=0):
    result = subprocess.run([binary, *map(str, args)], capture_output=True, text=True, timeout=60)
    if result.returncode != expected:
        raise AssertionError(
            f"{args}: expected exit {expected}, got {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def invalid_cases(binary, directory, source, checkpoint):
    output = directory / "invalid.out"
    data = source.read_bytes()
    malformed = (b"", data[: RECORD_SIZE - 1], b"\x14" + data[1:RECORD_SIZE])
    for i, contents in enumerate(malformed):
        path = directory / f"invalid-{i}.bin"
        path.write_bytes(contents)
        invoke(binary, "--mode", "train", "--input", path, "--output", output, expected=2)
    invoke(binary, "--input", directory / "missing.bin", "--output", output, expected=2)
    invoke(binary, "--input", source, "--output", output, expected=2)
    checkpoint.write_bytes(b"not a checkpoint")
    invoke(binary, "--input", source, "--output", output, expected=2)
    checkpoint.unlink()
    assert not output.exists()

    symlink = directory / "alias.bin"
    symlink.symlink_to(source)
    hardlink = directory / "hardlink.bin"
    hardlink.hardlink_to(source)
    for alias in (source, symlink, hardlink):
        invoke(binary, "--mode", "train", "--input", source, "--output", alias, expected=1)
    assert source.read_bytes() == data


def check_pair(binary, workdir, seed):
    workdir.mkdir()
    train, test = workdir / "train.bin", workdir / "test.bin"
    checkpoint = workdir / "model.ckpt"
    train_labels = make_data(train, 32, seed)
    test_labels = make_data(test, 12, seed + 100)
    invalid_cases(binary, workdir, train, checkpoint)
    invoke(binary, "--mode", "train", "--input", train, "--output", checkpoint)
    assert not checkpoint.is_symlink() and checkpoint.stat().st_nlink == 1
    assert 0 < checkpoint.stat().st_size <= 128 * 1024**2
    explicit, implicit, errors = (workdir / name for name in ("a.txt", "b.txt", "errors.txt"))
    before = checkpoint.read_bytes()
    invoke(binary, "--input", test, "--output", checkpoint, expected=1)
    invoke(binary, "--mode", "eval", "--input", test, "--output", explicit, "--errors", errors)
    invoke(binary, "--input", test, "--output", implicit)
    assert checkpoint.read_bytes() == before and explicit.read_bytes() == implicit.read_bytes()
    lines = explicit.read_text().splitlines()
    assert len(lines) == len(test_labels)
    assert all(line.isascii() and line.isdigit() and 1 <= len(line) <= 2 for line in lines)
    predictions = list(map(int, lines))
    assert all(0 <= predicted < 100 for predicted in predictions)
    wrong = [i for i, (pred, label) in enumerate(zip(predictions, test_labels)) if pred != label]
    assert errors.read_text().splitlines() == list(map(str, wrong))
    counts = Counter(train_labels)
    constant = min(counts, key=lambda label: (-counts[label], label))
    baseline = sum(label != constant for label in test_labels)
    print(f"seed={seed}: errors={len(wrong)}, baseline={baseline}, count={len(test_labels)}")
    assert 5 * len(wrong) <= baseline, "accuracy below the local synthetic acceptance threshold"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/submission"))
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    binary = args.binary.resolve()
    assert "CIFAR-100" in invoke(binary, "--help").stdout
    with tempfile.TemporaryDirectory(prefix="lab5-") as directory:
        for seed in range(args.pairs):
            check_pair(binary, Path(directory) / str(seed), seed)


if __name__ == "__main__":
    main()
