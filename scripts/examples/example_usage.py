#!/usr/bin/env python3
"""
Example usage script demonstrating the enhanced patch creation and validation tool.

This script shows how to:
1. Create sample tensor data
2. Save it as safetensors files
3. Use the patch creation tool to create and validate patches
4. Demonstrate both lossless and lossy compression scenarios
"""

import numpy as np
import tempfile
import subprocess
import sys
from pathlib import Path
from safetensors.numpy import save_file

def create_sample_model_data():
    """Create sample model data that simulates a small neural network."""
    # Simulate a small transformer-like model with realistic parameter changes
    model_v1 = {
        # Embedding layer
        'embeddings.weight': np.random.randn(1000, 512).astype(np.float32),

        # First transformer layer
        'layers.0.attention.query.weight': np.random.randn(512, 512).astype(np.float32),
        'layers.0.attention.query.bias': np.random.randn(512).astype(np.float32),
        'layers.0.attention.key.weight': np.random.randn(512, 512).astype(np.float32),
        'layers.0.attention.key.bias': np.random.randn(512).astype(np.float32),
        'layers.0.attention.value.weight': np.random.randn(512, 512).astype(np.float32),
        'layers.0.attention.value.bias': np.random.randn(512).astype(np.float32),

        # Feed forward
        'layers.0.feed_forward.linear1.weight': np.random.randn(512, 2048).astype(np.float32),
        'layers.0.feed_forward.linear1.bias': np.random.randn(2048).astype(np.float32),
        'layers.0.feed_forward.linear2.weight': np.random.randn(2048, 512).astype(np.float32),
        'layers.0.feed_forward.linear2.bias': np.random.randn(512).astype(np.float32),

        # Layer norms
        'layers.0.norm1.weight': np.ones(512).astype(np.float32),
        'layers.0.norm1.bias': np.zeros(512).astype(np.float32),
        'layers.0.norm2.weight': np.ones(512).astype(np.float32),
        'layers.0.norm2.bias': np.zeros(512).astype(np.float32),

        # Output layer
        'output.weight': np.random.randn(512, 1000).astype(np.float32),
        'output.bias': np.random.randn(1000).astype(np.float32),
    }

    # Create v2 by making realistic training-like updates
    model_v2 = {}
    for name, tensor in model_v1.items():
        if 'bias' in name or 'norm' in name:
            # Smaller updates for biases and norms
            model_v2[name] = tensor + np.random.randn(*tensor.shape).astype(np.float32) * 0.001
        else:
            # Larger updates for weights
            model_v2[name] = tensor + np.random.randn(*tensor.shape).astype(np.float32) * 0.01

    return model_v1, model_v2

def run_patch_example(temp_dir, model_v1, model_v2, scenario_name, allow_loss=False):
    """Run a patch creation example for the given scenario."""
    print(f"\n{'='*70}")
    print(f"Example: {scenario_name}")
    print(f"{'='*70}")

    # Save models to files
    v1_path = temp_dir / f"{scenario_name}_v1.safetensors"
    v2_path = temp_dir / f"{scenario_name}_v2.safetensors"
    patch_path = temp_dir / f"{scenario_name}.tpatch"

    save_file(model_v1, str(v1_path))
    save_file(model_v2, str(v2_path))

    # Calculate model sizes
    v1_size = v1_path.stat().st_size
    v2_size = v2_path.stat().st_size

    print(f"Model v1 size: {v1_size:,} bytes ({v1_size / (1024*1024):.1f} MB)")
    print(f"Model v2 size: {v2_size:,} bytes ({v2_size / (1024*1024):.1f} MB)")
    print(f"Total parameters: {sum(t.size for t in model_v1.values()):,}")
    print(f"Compression: {'Lossy' if allow_loss else 'Lossless'}")

    # Build command
    script_path = Path(__file__).parent / "create_patch.py"
    cmd = [
        sys.executable, str(script_path),
        "--src", str(v1_path),
        "--dest", str(v2_path),
        "--patch", str(patch_path),
        "--validate",
        "--checksum"
    ]

    if allow_loss:
        cmd.append("--allow_loss")

    # Run the patch creation
    print(f"\nRunning: {' '.join(cmd[-6:])}")  # Show just the key arguments

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if result.returncode == 0:
            patch_size = patch_path.stat().st_size
            compression_ratio = patch_size / v2_size * 100
            savings = (v2_size - patch_size) / (1024 * 1024)

            print(f"\n🎉 SUCCESS!")
            print(f"   Patch size: {patch_size:,} bytes ({patch_size / (1024*1024):.1f} MB)")
            print(f"   Compression ratio: {compression_ratio:.1f}%")
            print(f"   Space savings: {savings:.1f} MB")
            print(f"   Validation: ✅ PASSED")

        else:
            print(f"\n❌ FAILED (exit code: {result.returncode})")
            if result.stderr:
                print("Error output:", result.stderr)

        return result.returncode == 0

    except Exception as e:
        print(f"\n💥 ERROR: {e}")
        return False

def main():
    """Main example demonstrating various patch creation scenarios."""
    print("TensorTracker Patch Creation - Example Usage")
    print("=" * 70)
    print()
    print("This example demonstrates creating patches between model checkpoints")
    print("and validating the reconstruction quality.")

    # Create sample model data
    print("\n📦 Creating sample model data...")
    model_v1, model_v2 = create_sample_model_data()
    print(f"   Generated model with {len(model_v1)} layers")

    # Use temporary directory for files
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        results = {}

        # Example 1: Lossless compression
        results['lossless'] = run_patch_example(
            temp_path, model_v1, model_v2,
            "model_update_lossless",
            allow_loss=False
        )

        # Example 2: Lossy compression
        results['lossy'] = run_patch_example(
            temp_path, model_v1, model_v2,
            "model_update_lossy",
            allow_loss=True
        )

        # Example 3: Large difference scenario
        print(f"\n{'='*70}")
        print("Example: Large Model Changes")
        print(f"{'='*70}")
        print("Creating a scenario with larger parameter changes...")

        # Create model with bigger changes
        model_v3 = {}
        for name, tensor in model_v1.items():
            # Much larger updates to simulate major training steps
            if 'bias' in name or 'norm' in name:
                model_v3[name] = tensor + np.random.randn(*tensor.shape).astype(np.float32) * 0.01
            else:
                model_v3[name] = tensor + np.random.randn(*tensor.shape).astype(np.float32) * 0.1

        results['large_changes'] = run_patch_example(
            temp_path, model_v1, model_v3,
            "model_large_changes",
            allow_loss=False
        )

        # Summary
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")

        success_count = sum(results.values())
        total_count = len(results)

        for scenario, success in results.items():
            status = "✅ SUCCESS" if success else "❌ FAILED"
            print(f"  {scenario:<20} {status}")

        print(f"\nOverall: {success_count}/{total_count} examples completed successfully")

        if success_count == total_count:
            print("\n🎉 All examples completed successfully!")
            print("\nKey takeaways:")
            print("  • Lossless patches preserve exact precision but are larger")
            print("  • Lossy patches achieve better compression with slight precision loss")
            print("  • Validation ensures patches reconstruct correctly")
            print("  • Patch size depends on the magnitude of changes between models")
        else:
            print(f"\n⚠️  Some examples failed. Check the error messages above.")

        return 0 if success_count == total_count else 1

if __name__ == "__main__":
    exit(main())
