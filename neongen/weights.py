"""Verify the pinned local 3.5 classifiers without importing any model SDK.

Built with PriorLabs-TabPFN. Non-commercial use only. See docs/models.md.
"""

import argparse
import hashlib
from pathlib import Path

MODELS = {
    "tabpfn-v3.5": (
        "tabpfn-v3.5-20260909.safetensors",
        "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3",
    ),
    "tabpfn-v3.5-fast": (
        "tabpfn-v3.5-fast-20260909.safetensors",
        "14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550",
    ),
}


def verified(cache, name):
    if name not in MODELS:
        raise ValueError("本地权重校验仅支持 TabPFN 3.5 标准版和 Fast")
    filename, expected = MODELS[name]
    path = Path(cache).expanduser().resolve() / filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {filename}，请确认已按许可准备该版本的权重。")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{filename} 的 SHA-256 不符，请核对权重版本。")
    return path


def main():
    parser = argparse.ArgumentParser(description="仅检查本地 TabPFN 3.5 权重，不导入 SDK 或联网")
    parser.add_argument("directory", type=Path, help="已获授权的本地权重目录")
    parser.add_argument("--method", choices=MODELS, default="tabpfn-v3.5")
    args = parser.parse_args()
    try:
        file = verified(args.directory, args.method)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.method} · {file.name} · SHA-256 {MODELS[args.method][1]} ✓")


if __name__ == "__main__":
    main()
