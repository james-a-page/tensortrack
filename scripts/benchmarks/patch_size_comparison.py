#!/usr/bin/env python3
"""Create patch files between consecutive safetensor checkpoints and compare storage.

Writes patches to <checkpoints_dir>/patches and prints a summary comparing:
 - baseline: storing every full checkpoint
 - first full + patches: store only the first full checkpoint plus generated patch files

Usage:
  python scripts/patch_size_comparison.py [--checkpoints-dir PATH]
"""

from pathlib import Path
import argparse
import pprint
import sys

import tensortracker



def sizeof(path: Path) -> int:
    try:
        return path.stat().st_size
    except Exception:
        return 0


def fmt_bytes(n: int) -> str:
    if n is None:
        return "-"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024.0:
            return f"{n:3.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def main():
    p = argparse.ArgumentParser(description="Create tensorpatch files between safetensor checkpoints and compare sizes")
    p.add_argument("--checkpoints-dir", default="./temp/cifar/checkpoints", help="Directory with .safetensors checkpoints")
    p.add_argument("--ext", default=".safetensors", help="Checkpoint filename extension to look for")
    p.add_argument("--allow_loss", action=argparse.BooleanOptionalAction, default=False, help="allow tensortracker to use lossy encoding")
    args = p.parse_args()

    checkpoints_dir = Path(args.checkpoints_dir)
    if not checkpoints_dir.exists():
        print(f"Checkpoints directory not found: {checkpoints_dir}")
        sys.exit(1)

    patches_dir = checkpoints_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    # import tensortracker bindings
    try:
        import tensortracker as tt
    except Exception as e:
        print("Failed to import tensortracker bindings:", e)
        print("Ensure the Python package from this repo is installed (e.g. via pip install -e .) or available on PYTHONPATH.")
        sys.exit(1)

    ckpts = sorted([p for p in checkpoints_dir.iterdir() if p.is_file() and p.suffix == args.ext])
    print(f"Found {len(ckpts)} checkpoint(s) in {checkpoints_dir}")
    if len(ckpts) < 2:
        print("Need at least two checkpoints to produce patches. Exiting.")
        return

    for pth in ckpts:
        print("  ", pth.name)

    patch_paths = []
    for i in range(1, len(ckpts)):
        origin = ckpts[i - 1]
        dest = ckpts[i]
        out_patch = patches_dir / f"{origin.stem}__to__{dest.stem}.tpatch"
        print(f"Creating patch: {out_patch.name}  from {origin.name} -> {dest.name}")
        try:
            # binding: resolve_diff_and_write_patch(origin_path, dest_path, out_patch_path)
            tt.resolve_diff_and_write_patch(str(origin), str(dest), str(out_patch), args.allow_loss)
            patch_paths.append(out_patch)
        except Exception as e:
            print("  ERROR creating patch for pair:", origin.name, "->", dest.name)
            print("   ", e)

    # compute sizes
    full_sizes = [sizeof(p) for p in ckpts]
    patch_sizes = [sizeof(p) for p in patch_paths]

    baseline = sum(full_sizes)
    initial_plus_patches = full_sizes[0] + sum(patch_sizes) if full_sizes else 0

    print("\nStorage comparison:\n")
    print("  Baseline (all full checkpoints):", baseline, "bytes (", fmt_bytes(baseline), ")")
    print("  First full + patches:       ", initial_plus_patches, "bytes (", fmt_bytes(initial_plus_patches), ")")
    if baseline > 0:
        savings = 100.0 * (1.0 - (initial_plus_patches / baseline))
        print(f"  Relative savings: {savings:.2f}%")

    # detailed report
    rows = []
    for i, ck in enumerate(ckpts):
        full_sz = full_sizes[i]
        patch_sz = None if i == 0 else (patch_sizes[i - 1] if i - 1 < len(patch_sizes) else None)
        rows.append({
            "checkpoint": ck.name,
            "full_bytes": full_sz,
            "full_human": fmt_bytes(full_sz),
            "patch_bytes": patch_sz,
            "patch_human": fmt_bytes(patch_sz) if patch_sz is not None else None,
        })

    print("\nPer-checkpoint report:")
    pprint.pprint(rows)

    print('\nPatch ratio (patch size / dest full size) for each produced patch:')
    for i, p in enumerate(patch_paths):
        dest_full = full_sizes[i + 1] if i + 1 < len(full_sizes) else None
        if dest_full and dest_full > 0:
            ratio = patch_sizes[i] / dest_full
            print(f"  {p.name}: {patch_sizes[i]} bytes  (dest: {dest_full} bytes)  ratio: {ratio:.3f}")
        else:
            print("  ", p.name, " (no dest size available)")


if __name__ == "__main__":
    main()
