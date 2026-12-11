"""Read-only inventory of user-owned training optimizer states above 2 GiB."""

import argparse
import json
from pathlib import Path


PROTECTED = (
    "p05-lineb-v2-00CD1k41", "h-conductor-qwen25-full-s200-g8-gemma-bf16ckpt-20261013",
    "prospective-1360-paper", "step2-graft-4dom-oe8F7Owh", "models", "zskj-hub", "huggingface",
)


def annotate(path, root):
    stat = path.stat()
    relative = path.relative_to(root)
    parts = relative.parts
    protected = bool(set(parts) & set(PROTECTED))
    if protected:
        status = "保留"
        reason = "位于当前论文主编排器或正式实验资产目录"
    elif "p05-review-VLsxQgC9" in parts:
        status = "优先送审"
        reason = "早期代码审核分支的步数 60 优化器，后续采用独立的 LineB-v2 主编排器"
    elif any(part.endswith("-smoke") for part in parts):
        status = "优先送审"
        reason = "历史 smoke 的第 2 步恢复状态，正式实验保留独立 checkpoint"
    else:
        status = "复核历史续训需求"
        reason = "历史实验结束点的优化器，删除会失去同优化器状态续训能力，保留相邻模型权重"
    return {"path": str(path), "logical_bytes": stat.st_size, "allocated_bytes": stat.st_blocks * 512,
            "links": stat.st_nlink, "status": status, "reason": reason,
            "sibling_weight_names": sorted(p.name for p in path.parent.iterdir()
              if p.name.startswith(("policy-step-", "adapter_model", "model", "pytorch_model")))}


def directory_row(path, status, reason):
    files = [file.stat() for file in path.rglob("*") if file.is_file() and not file.is_symlink()]
    return {"path": str(path), "logical_bytes": sum(info.st_size for info in files),
            "allocated_bytes": sum(info.st_blocks * 512 for info in files),
            "status": status, "reason": reason}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    rows, directories = [], []
    for folder in ("operations", "runs"):
        for path in (root / folder).rglob("optimizer.pt"):
            if path.is_symlink() or not path.is_file() or path.stat().st_size < 2 * 1024**3:
                continue
            if not path.resolve().is_relative_to(root):
                continue
            row = annotate(path, root)
            rows.append(row)
            for artifact in path.parent.glob("policy-step-*"):
                if artifact.is_dir() and not artifact.is_symlink():
                    directories.append(directory_row(artifact, "保留",
                                                      "独立推理权重，可用于历史复现或当前正式实验"))
            if path.parent.name.startswith("checkpoint-"):
                directories.append(directory_row(path.parent, "复核整目录",
                                                  "全目录含优化器与模型权重，会与单文件体积重复"))
    protected_7b = root / "runs/h-conductor-qwen25-full-s200-g8-gemma-bf16ckpt-20261013/inference-checkpoints/step-000200"
    if protected_7b.is_dir():
        directories.append(directory_row(protected_7b, "保留", "Track 3 的第二编排器"))
    print(json.dumps({"entries": sorted(rows, key=lambda row: (-row["logical_bytes"], row["path"])),
                      "checkpoint_directories": sorted(directories, key=lambda row: row["path"]),
                      "deleted": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
