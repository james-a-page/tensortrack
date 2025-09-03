#!/usr/bin/env python3
"""
Debug script to understand the exact format returned by apply_patch_from_files.
This will help us fix the reconstruction validation issues.
"""

import tensortracker as tt
import numpy as np
import sys
from pathlib import Path

def debug_patch_format(src_path, patch_path):
    """Debug the format of data returned by apply_patch_from_files."""

    print(f"Debugging patch format for:")
    print(f"  Source: {src_path}")
    print(f"  Patch: {patch_path}")
    print()

    try:
        # Apply patch and get raw data
        reconstructed = tt.apply_patch_from_files(src_path, patch_path)

        print(f"Number of reconstructed tensors: {len(reconstructed)}")
        print()

        # Examine first few tensors in detail
        for i, tensor_data in enumerate(reconstructed[:3]):  # Look at first 3 tensors
            print(f"=== Tensor {i+1} ===")

            # Unpack the tuple
            print(f"Tuple length: {len(tensor_data)}")
            print(f"Tuple contents:")
            for j, item in enumerate(tensor_data):
                print(f"  [{j}]: {type(item)} - {repr(item)[:100]}...")

            # Try to extract fields assuming standard format
            if len(tensor_data) >= 4:
                name, dtype_str, shape, data_bytes = tensor_data[:4]

                print(f"Name: {name} (type: {type(name)})")
                print(f"Dtype string: {dtype_str} (type: {type(dtype_str)})")
                print(f"Shape: {shape} (type: {type(shape)})")
                print(f"Data bytes length: {len(data_bytes)} (type: {type(data_bytes)})")

                # Try to understand the data format
                if hasattr(data_bytes, '__iter__'):
                    print(f"First 10 data elements: {list(data_bytes)[:10]}")

                # Calculate expected size for different dtypes
                if shape:
                    total_elements = np.prod(shape) if hasattr(shape, '__iter__') else shape
                    print(f"Expected elements: {total_elements}")
                    print(f"Expected bytes for float32: {total_elements * 4}")
                    print(f"Expected bytes for float16: {total_elements * 2}")
                    print(f"Actual bytes: {len(data_bytes)}")

                    # Check if this is a float16/float32 issue
                    if len(data_bytes) == total_elements * 2:
                        print("  -> Looks like float16 data!")
                    elif len(data_bytes) == total_elements * 4:
                        print("  -> Looks like float32 data!")
                    else:
                        print(f"  -> Unexpected size ratio: {len(data_bytes) / (total_elements * 4):.2f}x float32")

            print()

    except Exception as e:
        print(f"Error during debugging: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main debug function."""

    if len(sys.argv) != 3:
        print("Usage: python debug_patch_format.py <source_file> <patch_file>")
        print("Example: python debug_patch_format.py ../models/llama3.2-1b/basellama.safetensors ../models/llama3.2-1b/biomed-ft-lossy.tpatch")
        return 1

    src_path = sys.argv[1]
    patch_path = sys.argv[2]

    # Check files exist
    if not Path(src_path).exists():
        print(f"ERROR: Source file does not exist: {src_path}")
        return 1

    if not Path(patch_path).exists():
        print(f"ERROR: Patch file does not exist: {patch_path}")
        return 1

    debug_patch_format(src_path, patch_path)
    return 0

if __name__ == "__main__":
    exit(main())
