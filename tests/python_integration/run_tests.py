#!/usr/bin/env python3
"""
Test runner for TensorTracker Python integration tests.

This script runs the comprehensive integration tests to verify that tensor
reconstruction works correctly across different scenarios.

Usage:
    python run_tests.py [--verbose] [--specific-test TEST_NAME]
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are available."""
    missing = []

    try:
        import tensortracker
        print("✓ tensortracker available")
    except ImportError:
        missing.append("tensortracker")
        print("✗ tensortracker not available - run 'maturin develop' to build")

    try:
        import numpy
        print("✓ numpy available")
    except ImportError:
        missing.append("numpy")
        print("✗ numpy not available")

    try:
        import safetensors
        print("✓ safetensors available")
    except ImportError:
        missing.append("safetensors")
        print("✗ safetensors not available - install with 'pip install safetensors'")

    try:
        import pytest
        print("✓ pytest available")
    except ImportError:
        missing.append("pytest")
        print("✗ pytest not available - install with 'pip install pytest'")

    return missing

def run_tests(verbose=False, specific_test=None):
    """Run the integration tests."""
    current_dir = Path(__file__).parent
    test_file = current_dir / "test_core_functionality.py"

    if not test_file.exists():
        print(f"Error: Test file not found: {test_file}")
        return False

    # Build pytest command
    cmd = ["python", "-m", "pytest"]

    if verbose:
        cmd.append("-v")
        cmd.append("-s")

    if specific_test:
        cmd.append(f"{test_file}::{specific_test}")
    else:
        cmd.append(str(test_file))

    # Add additional options
    cmd.extend(["--tb=short", "--color=yes"])

    print(f"Running command: {' '.join(cmd)}")
    print("-" * 60)

    # Run tests
    try:
        result = subprocess.run(cmd, cwd=current_dir)
        return result.returncode == 0
    except Exception as e:
        print(f"Error running tests: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Run TensorTracker integration tests")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="Run tests in verbose mode")
    parser.add_argument("-t", "--specific-test", type=str,
                       help="Run a specific test class or method")
    parser.add_argument("--check-deps", action="store_true",
                       help="Only check dependencies, don't run tests")

    args = parser.parse_args()

    print("TensorTracker Integration Test Runner")
    print("=" * 40)

    # Check dependencies
    print("Checking dependencies...")
    missing = check_dependencies()

    if missing:
        print(f"\nMissing dependencies: {', '.join(missing)}")
        if "tensortracker" in missing:
            print("To install tensortracker, run: maturin develop")
        if any(dep in missing for dep in ["numpy", "safetensors", "pytest"]):
            print("To install Python dependencies, run: pip install numpy safetensors pytest")
        return 1

    if args.check_deps:
        print("\nAll dependencies available!")
        return 0

    # Run tests
    print("\nRunning integration tests...")
    success = run_tests(verbose=args.verbose, specific_test=args.specific_test)

    if success:
        print("\n✓ All core functionality tests passed!")
        print("Note: Core functionality tests focus on reliable single-tensor operations.")
        print("Multi-tensor operations have known limitations documented in README.md")
        return 0
    else:
        print("\n✗ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
