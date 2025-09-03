#!/usr/bin/env python3
"""
Test script to generate sample safetensors files and test the enhanced patch creation script.

This script creates test scenarios with different types of tensor changes to validate
the patch creation and reconstruction functionality.
"""

import numpy as np
import tempfile
import subprocess
import sys
from pathlib import Path
from safetensors.numpy import save_file

def create_test_tensors():
    """Create various test tensor scenarios."""
    scenarios = {}

    # Scenario 1: Simple float32 tensors with small changes
    scenarios['simple_float32'] = {
        'origin': {
            'layer1': np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            'layer2': np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        },
        'dest': {
            'layer1': np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float32),
            'layer2': np.array([[1.1, 2.1], [3.1, 4.1]], dtype=np.float32)
        }
    }

    # Scenario 2: Mixed data types
    scenarios['mixed_types'] = {
        'origin': {
            'float_tensor': np.array([1.0, 2.0, 3.0], dtype=np.float32),
            'int_tensor': np.array([1, 2, 3, 4], dtype=np.int32),
            'double_tensor': np.array([1.0, 2.0], dtype=np.float64)
        },
        'dest': {
            'float_tensor': np.array([1.5, 2.5, 3.5], dtype=np.float32),
            'int_tensor': np.array([2, 3, 4, 5], dtype=np.int32),
            'double_tensor': np.array([1.1, 2.1], dtype=np.float64)
        }
    }

    # Scenario 3: Larger tensors
    scenarios['large_tensors'] = {
        'origin': {
            'matrix': np.random.randn(50, 50).astype(np.float32),
            'vector': np.random.randn(1000).astype(np.float32)
        },
        'dest': None  # Will be created by adding noise
    }

    # Add noise to large tensors for dest
    scenarios['large_tensors']['dest'] = {
        'matrix': scenarios['large_tensors']['origin']['matrix'] + 0.01 * np.random.randn(50, 50).astype(np.float32),
        'vector': scenarios['large_tensors']['origin']['vector'] + 0.01 * np.random.randn(1000).astype(np.float32)
    }

    # Scenario 4: Zero to non-zero transition
    scenarios['zero_to_nonzero'] = {
        'origin': {
            'zeros': np.zeros((10, 10), dtype=np.float32),
            'small_values': np.ones((5, 5), dtype=np.float32) * 0.001
        },
        'dest': {
            'zeros': np.ones((10, 10), dtype=np.float32),
            'small_values': np.ones((5, 5), dtype=np.float32) * 0.1
        }
    }

    # Scenario 5: Identical tensors (should produce minimal patch)
    identical_data = {
        'unchanged': np.array([1.0, 2.0, 3.0], dtype=np.float32),
        'matrix': np.eye(3, dtype=np.float32)
    }
    scenarios['identical'] = {
        'origin': identical_data,
        'dest': identical_data.copy()
    }

    return scenarios

def run_patch_test(scenario_name, origin_data, dest_data, temp_dir, allow_loss=False):
    """Run patch creation and validation for a single scenario."""
    print(f"\n{'='*60}")
    print(f"Testing scenario: {scenario_name}")
    print(f"{'='*60}")

    # Create file paths
    origin_path = temp_dir / f"{scenario_name}_origin.safetensors"
    dest_path = temp_dir / f"{scenario_name}_dest.safetensors"
    patch_path = temp_dir / f"{scenario_name}.tpatch"

    # Save tensors to files
    save_file(origin_data, str(origin_path))
    save_file(dest_data, str(dest_path))

    print(f"Origin file: {origin_path.name}")
    print(f"Dest file: {dest_path.name}")
    print(f"Tensor count: {len(origin_data)}")

    # Get the path to the patch script
    script_path = Path(__file__).parent / "create_patch.py"

    # Run the patch creation script
    cmd = [
        sys.executable, str(script_path),
        "--src", str(origin_path),
        "--dest", str(dest_path),
        "--patch", str(patch_path),
        "--validate",
        "--checksum"
    ]

    if allow_loss:
        cmd.append("--allow_loss")

    print(f"\nRunning command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)

        print("\nSTDOUT:")
        print(result.stdout)

        if result.stderr:
            print("\nSTDERR:")
            print(result.stderr)

        if result.returncode == 0:
            print(f"✅ SUCCESS: {scenario_name} test passed")
        else:
            print(f"❌ FAILED: {scenario_name} test failed (exit code: {result.returncode})")

        return result.returncode == 0

    except Exception as e:
        print(f"❌ EXCEPTION: Error running test for {scenario_name}: {e}")
        return False

def main():
    """Run all test scenarios."""
    print("TensorTracker Patch Script Test Suite")
    print("=" * 50)

    # Create test scenarios
    scenarios = create_test_tensors()

    # Use temporary directory for test files
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        print(f"Using temporary directory: {temp_path}")

        results = {}

        # Test each scenario
        for scenario_name, data in scenarios.items():
            success = run_patch_test(
                scenario_name,
                data['origin'],
                data['dest'],
                temp_path,
                allow_loss=False
            )
            results[scenario_name] = success

        # Test lossy compression with a suitable scenario
        print(f"\n{'='*60}")
        print("Testing lossy compression")
        print(f"{'='*60}")

        lossy_success = run_patch_test(
            "large_tensors_lossy",
            scenarios['large_tensors']['origin'],
            scenarios['large_tensors']['dest'],
            temp_path,
            allow_loss=True
        )
        results['large_tensors_lossy'] = lossy_success

        # Print summary
        print(f"\n{'='*60}")
        print("TEST SUMMARY")
        print(f"{'='*60}")

        total_tests = len(results)
        passed_tests = sum(results.values())

        for scenario, success in results.items():
            status = "✅ PASS" if success else "❌ FAIL"
            print(f"{scenario:<25} {status}")

        print(f"\nTotal: {passed_tests}/{total_tests} tests passed")

        if passed_tests == total_tests:
            print("🎉 All tests passed!")
            return 0
        else:
            print("💥 Some tests failed!")
            return 1

if __name__ == "__main__":
    exit(main())
