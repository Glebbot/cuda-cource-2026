"""FP32 CIFAR-100 reference. Requires NumPy and PyTorch (no torchvision).

Use `eval` to compare with saved C++ predictions, `check-step` to run a
one-step C++ gradient check, or `train` for an independent PyTorch baseline.
"""

import argparse
import math
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MAGIC = b"GLB5FP32"
VERSION = 1
HEADER = struct.Struct("<8sII")
IMAGE_SHAPE = (3, 32, 32)
RECORD_SIZE = 2 + math.prod(IMAGE_SHAPE)
CLASSES = 100


class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (3, 16, 32, 48, 48, 64)
        self.convs = nn.ModuleList(
            nn.Conv2d(src, dst, kernel_size=3, stride=1, padding=1, bias=True)
            for src, dst in zip(channels[:-1], channels[1:], strict=True)
        )
        self.linear1 = nn.Linear(1024, 128)
        self.norm = nn.LayerNorm(128, eps=1e-5)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, CLASSES)

    def forward(self, x, trace=None):
        for i, conv in enumerate(self.convs, start=1):
            x = F.relu(conv(x))
            if i in (1, 2, 5):
                x = F.max_pool2d(x, kernel_size=2, stride=2)
            if trace is not None:
                trace.append((f"conv{i}", x))
        linear1 = self.linear1(x.flatten(1))
        norm_relu = F.relu(self.norm(linear1))
        linear2_relu = F.relu(self.linear2(norm_relu))
        logits = self.linear3(linear2_relu)
        if trace is not None:
            trace.extend(
                (
                    ("linear1", linear1),
                    ("norm_relu", norm_relu),
                    ("linear2_relu", linear2_relu),
                    ("logits", logits),
                )
            )
        return logits

    def checkpoint_parameters(self):
        # Conv/linear weights are already OIHW/OI; LayerNorm weight/bias are gamma/beta.
        modules = [(f"conv{i}", conv) for i, conv in enumerate(self.convs, start=1)]
        modules += [
            ("linear1", self.linear1),
            ("norm", self.norm),
            ("linear2", self.linear2),
            ("linear3", self.linear3),
        ]
        for name, layer in modules:
            yield f"{name}.weight", layer.weight
            yield f"{name}.bias", layer.bias


def make_model(device):
    # Keep both matmul and cuDNN convolutions in FP32 on CUDA as well as on CPU.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    return Reference().to(device=device, dtype=torch.float32)


def read_checkpoint(path, model):
    count = sum(p.numel() for _, p in model.checkpoint_parameters())
    with path.open("rb") as file:
        header = file.read(HEADER.size)
        if len(header) != HEADER.size or HEADER.unpack(header) != (MAGIC, VERSION, count):
            raise ValueError(f"{path}: invalid checkpoint header (expected {count} parameters)")
        payload = file.read(4 * count + 1)
    if len(payload) != 4 * count:
        raise ValueError(f"{path}: invalid checkpoint payload size")
    weights = np.frombuffer(payload, dtype="<f4").astype(np.float32)
    if not np.isfinite(weights).all():
        raise ValueError(f"{path}: non-finite checkpoint parameter")
    return weights


@torch.no_grad()
def load_weights(model, weights):
    offset = 0
    for _, param in model.checkpoint_parameters():
        end = offset + param.numel()
        param.copy_(torch.from_numpy(weights[offset:end]).reshape(param.shape))
        offset = end


def write_checkpoint(path, model):
    weights = np.concatenate(
        [p.detach().cpu().numpy().reshape(-1) for _, p in model.checkpoint_parameters()]
    ).astype("<f4", copy=False)
    if not np.isfinite(weights).all():
        raise ValueError("cannot save non-finite model parameters")
    with path.open("wb") as file:
        file.write(HEADER.pack(MAGIC, VERSION, weights.size))
        file.write(weights.tobytes())


class Cifar100:
    def __init__(self, path):
        if not path.is_file():
            raise ValueError(f"{path}: expected a regular CIFAR-100 file")
        count, remainder = divmod(path.stat().st_size, RECORD_SIZE)
        if not count or remainder:
            raise ValueError(f"{path}: empty or truncated CIFAR-100 file")
        self.records = np.memmap(path, mode="r", dtype=np.uint8, shape=(count, RECORD_SIZE))
        self.labels = self.records[:, 1]
        if (self.records[:, 0] >= 20).any() or (self.labels >= CLASSES).any():
            raise ValueError(f"{path}: invalid coarse or fine label")

    def __len__(self):
        return len(self.records)

    def batch(self, indices, device):
        pixels = self.records[indices, 2:].astype(np.float32)
        pixels *= np.float32(2.0 / 255.0)
        pixels -= np.float32(1.0)
        labels = self.labels[indices].astype(np.int64)
        return (
            torch.from_numpy(pixels.reshape(-1, *IMAGE_SHAPE)).to(device),
            torch.from_numpy(labels).to(device),
        )


def batches(indices, size):
    for offset in range(0, len(indices), size):
        yield indices[offset : offset + size]


@torch.inference_mode()
def evaluate(model, data, indices, size, device):
    model.eval()
    predictions = []
    total_loss = 0.0
    for rows in batches(indices, size):
        x, y = data.batch(rows, device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions), total_loss / len(indices)


def print_metrics(name, predictions, labels, loss=None):
    accuracy = float(np.mean(predictions == labels))
    loss_text = "" if loss is None else f" mean_loss={loss:.8g}"
    print(f"{name}: n={len(labels)} top1={accuracy:.8g} error_rate={1 - accuracy:.8g}{loss_text}")


def read_predictions(path, count):
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) != count or any(re.fullmatch(r"[0-9]{1,2}", line) is None for line in lines):
        raise ValueError(f"{path}: expected {count} classes (0–99), one per line")
    return np.array([int(line) for line in lines], dtype=np.int64)


def eval_command(args):
    data = Cifar100(args.input)
    model = make_model(args.device)
    weights = args.weights if args.weights is not None else args.input.with_name("model.ckpt")
    load_weights(model, read_checkpoint(weights, model))
    predictions, loss = evaluate(model, data, np.arange(len(data)), args.batch, args.device)
    print_metrics("PyTorch", predictions, data.labels, loss)
    if args.cpp_predictions is None:
        return int(not math.isfinite(loss))
    cpp_predictions = read_predictions(args.cpp_predictions, len(data))
    print_metrics("C++", cpp_predictions, data.labels, args.cpp_loss)
    mismatches = np.flatnonzero(predictions != cpp_predictions)
    print(f"prediction mismatches: {len(mismatches)}/{len(data)}")
    if len(mismatches):
        print(f"first mismatching record indices: {mismatches[:10].tolist()}")
    loss_ok = math.isfinite(loss)
    if args.cpp_loss is not None:
        delta = abs(loss - args.cpp_loss)
        loss_ok = loss_ok and delta <= args.loss_atol
        print(f"mean loss absolute difference: {delta:.8g} (limit {args.loss_atol:g})")
    return int(bool(len(mismatches)) or not loss_ok)


def check_activations(actual, trace):
    offset = 0
    passed = True
    for name, tensor in trace:
        expected = tensor.detach().cpu().numpy().reshape(-1)
        end = offset + len(expected)
        if end > len(actual):
            raise ValueError(f"truncated activations at {name}")
        part = actual[offset:end]
        ok = np.allclose(part, expected, rtol=2e-4, atol=1e-4)
        print(f"{name:15} max_abs_error={np.max(np.abs(part - expected)):.6g} pass={ok}")
        passed &= ok
        offset = end
    return passed and offset == len(actual)


def step_command(args):
    if args.batch > 128:
        raise ValueError("C++ --batch-size must be in [1, 128]")
    if args.lr > np.finfo(np.float32).max or (lr := float(np.float32(args.lr))) == 0:
        raise ValueError("--lr must round to a positive finite FP32 number")
    data = Cifar100(args.input)
    model = make_model("cpu")
    with tempfile.TemporaryDirectory(prefix="lab5-step-") as temp:
        initial_path = Path(temp) / "initial.ckpt"
        final_path = Path(temp) / "final.ckpt"
        trace_path = Path(temp) / "trace.f32"
        result = subprocess.run(
            [
                str(args.executable.resolve(strict=True)),
                "--mode",
                "train",
                "--input",
                str(args.input.resolve()),
                "--output",
                str(final_path),
                "--dump-initial",
                str(initial_path),
                "--dump-activations",
                str(trace_path),
                "--steps",
                "1",
                "--validation",
                "0",
                "--no-shuffle",
                "--batch-size",
                str(args.batch),
                "--lr",
                str(lr),
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        print(result.stdout, end="")
        actual = np.fromfile(trace_path, dtype="<f4")
        initial = read_checkpoint(initial_path, model)
        final = read_checkpoint(final_path, model)
    if np.array_equal(initial, final):
        print("C++ weights did not change; the gradient check cannot pass.")
        return 1

    load_weights(model, initial)
    model.to(args.device)
    model.train()
    count = min(args.batch, len(data))
    x, y = data.batch(slice(0, count), args.device)
    trace = []
    loss = F.cross_entropy(model(x, trace), y)
    loss.backward()
    print(f"PyTorch first batch: n={count} lr={lr:.9g} mean_loss={loss.item():.8g}")
    forward_ok = check_activations(actual, trace)
    cpp_loss = re.search(r"\btrain_loss=(\S+)", result.stdout)
    loss_ok = cpp_loss is not None and abs(float(cpp_loss[1]) - loss.item()) <= 1e-4
    print(f"first-batch loss comparison: pass={loss_ok}")

    # v starts at zero: the first momentum SGD step is w1 = w0 - lr * grad.
    # Subtract in FP64 so only rounding from the stored FP32 update is amplified.
    initial = initial.astype(np.float64)
    final = final.astype(np.float64)
    inferred = (initial - final) / lr
    rounding = np.finfo(np.float32).eps * np.maximum(np.abs(initial), np.abs(final)) / lr
    offset = 0
    failures = 0
    for name, param in model.checkpoint_parameters():
        end = offset + param.numel()
        expected = param.grad.detach().cpu().numpy().reshape(-1).astype(np.float64)
        error = np.abs(inferred[offset:end] - expected)
        allowed = args.atol + args.rtol * np.abs(expected) + rounding[offset:end]
        bad = np.count_nonzero(~np.isfinite(expected) | (error > allowed))
        print(f"{name:15} max_abs_error={error.max():.6g} outside_tolerance={bad}/{len(error)}")
        failures += bad
        offset = end
    print(f"gradient check: {failures}/{offset} outside tolerance (including FP32 rounding)")
    return int(failures != 0 or not forward_ok or not loss_ok)


def read_indices(path, count):
    indices = [int(token) for token in path.read_text(encoding="ascii").split()]
    if not indices or any(i < 0 or i >= count for i in indices):
        raise ValueError(f"{path}: expected nonempty, 0-based record indices below {count}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{path}: duplicate record indices")
    return np.array(indices, dtype=np.int64)


def train_command(args):
    data = Cifar100(args.input)
    validation = (
        read_indices(args.validation_indices, len(data)) if args.validation_indices else None
    )
    if args.train_indices is not None:
        train = read_indices(args.train_indices, len(data))
        if validation is not None and np.intersect1d(train, validation).size:
            raise ValueError("training and validation indices overlap")
    else:
        train = np.arange(len(data))
        if validation is not None:
            train = np.setdiff1d(train, validation, assume_unique=True)
    if not len(train):
        raise ValueError("training split is empty")

    for source in (args.input, args.train_indices, args.validation_indices, args.initial_weights):
        if source is not None and (
            args.output.resolve() == source.resolve()
            or (args.output.exists() and args.output.samefile(source))
        ):
            raise ValueError(f"output aliases an input: {source}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_model(args.device)
    if args.initial_weights is not None:
        load_weights(model, read_checkpoint(args.initial_weights, model))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    budget = args.epochs * math.ceil(len(train) / args.batch)
    step = 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train if args.no_shuffle else rng.permutation(train)
        correct = 0
        total_loss = 0.0
        for rows in batches(order, args.batch):
            x, y = data.batch(rows, args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            progress = step / (budget - 1) if budget > 1 else 0.0
            optimizer.param_groups[0]["lr"] = args.lr * (
                0.1 + 0.45 * (1 + math.cos(math.pi * progress))
            )
            optimizer.step()
            step += 1
            total_loss += loss.item() * len(rows)
            correct += (logits.detach().argmax(dim=1) == y).sum().item()
        print(
            f"epoch {epoch} train: mean_loss={total_loss / len(train):.8g} "
            f"top1={correct / len(train):.8g}"
        )
        if validation is not None:
            predictions, loss = evaluate(model, data, validation, args.batch, args.device)
            print_metrics(f"epoch {epoch} validation", predictions, data.labels[validation], loss)
    print(f"fit_seconds={time.perf_counter() - start:.6f}")
    write_checkpoint(args.output, model)
    return 0


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative_float(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return value


def positive_float(text):
    value = nonnegative_float(text)
    if value == 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", type=Path, required=True, help="CIFAR-100 binary file")
    common.add_argument("--device", default="cpu", help="PyTorch device (e.g. cpu or cuda:0)")

    evaluation = commands.add_parser("eval", parents=[common], help="compare saved predictions")
    evaluation.add_argument("--weights", type=Path, help="defaults to model.ckpt next to input")
    evaluation.add_argument("--cpp-predictions", type=Path, help="compare with these predictions")
    evaluation.add_argument("--cpp-loss", type=nonnegative_float, help="optional C++ mean CE")
    evaluation.add_argument("--loss-atol", type=nonnegative_float, default=1e-4)
    evaluation.add_argument("--batch-size", dest="batch", type=positive_int, default=16)
    evaluation.set_defaults(handler=eval_command)

    step = commands.add_parser("check-step", parents=[common], help="compare one C++ SGD step")
    step.add_argument("--executable", type=Path, required=True, help="path to C++ executable")
    step.add_argument("--batch-size", dest="batch", type=positive_int, default=8, metavar="N")
    step.add_argument("--lr", type=positive_float, default=0.01)
    step.add_argument("--atol", type=nonnegative_float, default=5e-5)
    step.add_argument("--rtol", type=nonnegative_float, default=1e-2)
    step.set_defaults(handler=step_command)

    train = commands.add_parser("train", parents=[common], help="train a PyTorch baseline")
    train.add_argument("--output", type=Path, required=True, help="output GLB5FP32 checkpoint")
    train.add_argument("--train-indices", type=Path, help="0-based indices, whitespace separated")
    train.add_argument("--validation-indices", type=Path, help="0-based indices to hold out")
    train.add_argument("--initial-weights", type=Path, help="optional input checkpoint")
    train.add_argument("--epochs", type=positive_int, default=1)
    train.add_argument("--batch-size", dest="batch", type=positive_int, default=64)
    train.add_argument("--lr", type=positive_float, default=0.03, help="initial cosine-decay LR")
    train.add_argument("--momentum", type=nonnegative_float, default=0.9)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--no-shuffle", action="store_true", help="keep supplied or file order")
    train.set_defaults(handler=train_command)

    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
