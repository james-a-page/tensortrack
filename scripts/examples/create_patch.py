import tensortracker as tt
import argparse
import hashlib
import numpy as np
from pathlib import Path
from safetensors import safe_open
from safetensors.numpy import save_file


def load_safetensors(file_path):
    """Load tensors from a safetensors file into a dictionary."""
    tensors = {}
    with safe_open(file_path, framework="np") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def compute_tensor_checksum(tensors_dict):
    """Compute a checksum for a dictionary of tensors."""
    hasher = hashlib.sha256()

    # Sort by key name for consistent ordering
    for key in sorted(tensors_dict.keys()):
        tensor = tensors_dict[key]
        # Include tensor name, shape, dtype, and data in the hash
        hasher.update(key.encode('utf-8'))
        hasher.update(str(tensor.shape).encode('utf-8'))
        hasher.update(str(tensor.dtype).encode('utf-8'))
        hasher.update(tensor.tobytes())

    return hasher.hexdigest()


def tensors_equal(tensor1, tensor2, rtol=1e-5, atol=1e-8):
    """Check if two tensors are equal within tolerance."""
    if tensor1.shape != tensor2.shape:
        return False
    if tensor1.dtype != tensor2.dtype:
        return False
    return np.allclose(tensor1, tensor2, rtol=rtol, atol=atol)


def validate_reconstruction(original_dict, reconstructed_dict, allow_loss=False):
    """Validate that reconstructed tensors match the original."""
    # Check that we have the same number of tensors
    if len(original_dict) != len(reconstructed_dict):
        print(f"  ERROR: Tensor count mismatch. Original: {len(original_dict)}, Reconstructed: {len(reconstructed_dict)}")
        return False

    # Check each tensor
    tolerance = (1e-3, 1e-4) if allow_loss else (1e-5, 1e-8)
    rtol, atol = tolerance

    all_match = True
    perfect_matches = 0
    lossy_matches = 0
    failed_matches = 0
    max_observed_diff = 0.0

    for name in original_dict:
        if name not in reconstructed_dict:
            print(f"  ERROR: Tensor '{name}' missing from reconstruction")
            all_match = False
            failed_matches += 1
            continue

        original_tensor = original_dict[name]
        reconstructed_tensor = reconstructed_dict[name]

        if not tensors_equal(original_tensor, reconstructed_tensor, rtol=rtol, atol=atol):
            if allow_loss:
                # For lossy compression, check if within reasonable bounds
                diff = np.abs(original_tensor - reconstructed_tensor)
                max_diff = np.max(diff)
                max_observed_diff = max(max_observed_diff, max_diff)

                # Check if differences are within reasonable lossy bounds
                if max_diff > 0.01:  # 1% difference seems too high even for lossy
                    print(f"  ERROR: Tensor '{name}' max difference {max_diff} exceeds reasonable lossy bounds")
                    all_match = False
                    failed_matches += 1
                else:
                    lossy_matches += 1
            else:
                print(f"  ERROR: Tensor '{name}' reconstruction mismatch")
                print(f"    Original shape: {original_tensor.shape}, dtype: {original_tensor.dtype}")
                print(f"    Reconstructed shape: {reconstructed_tensor.shape}, dtype: {reconstructed_tensor.dtype}")
                if original_tensor.shape == reconstructed_tensor.shape:
                    diff = np.abs(original_tensor - reconstructed_tensor)
                    max_diff = np.max(diff)
                    mean_diff = np.mean(diff)
                    print(f"    Max difference: {max_diff}, Mean difference: {mean_diff}")
                all_match = False
                failed_matches += 1
        else:
            perfect_matches += 1

    # Print summary
    total_tensors = len(original_dict)
    print(f"  Validation summary:")
    print(f"    Total tensors: {total_tensors}")
    if perfect_matches > 0:
        print(f"    Perfect matches: {perfect_matches}")
    if lossy_matches > 0:
        print(f"    Lossy matches (within bounds): {lossy_matches}")
        print(f"    Max observed difference: {max_observed_diff}")
    if failed_matches > 0:
        print(f"    Failed matches: {failed_matches}")

    return all_match


def main():
    p = argparse.ArgumentParser(description="Create tensorpatch files between safetensor checkpoints, apply patches, and validate reconstruction")
    p.add_argument("--src", required=True, help="Source safetensors file")
    p.add_argument("--dest", required=True, help="Destination safetensors file")
    p.add_argument("--patch", default="patch.tpatch", help="Output patch file path")
    p.add_argument("--allow_loss", action=argparse.BooleanOptionalAction, default=False,
                   help="Allow tensortracker to use lossy encoding")
    p.add_argument("--validate", action=argparse.BooleanOptionalAction, default=True,
                   help="Validate reconstruction by applying the patch")
    p.add_argument("--checksum", action=argparse.BooleanOptionalAction, default=True,
                   help="Compare checksums of original and reconstructed tensors")

    args = p.parse_args()

    src_file = Path(args.src)
    dest_file = Path(args.dest)
    out_file = Path(args.patch)

    # Check that input files exist
    if not src_file.exists():
        print(f"ERROR: Source file does not exist: {src_file}")
        return 1

    if not dest_file.exists():
        print(f"ERROR: Destination file does not exist: {dest_file}")
        return 1

    print(f"Creating patch from {src_file.name} -> {dest_file.name}")
    print(f"Output patch: {out_file}")
    print(f"Allow lossy compression: {args.allow_loss}")

    # Create the patch
    try:
        tt.resolve_diff_and_write_patch(str(src_file), str(dest_file), str(out_file), args.allow_loss)
        print(f"✓ Patch created successfully: {out_file}")

        # Get patch file size
        patch_size = out_file.stat().st_size
        dest_size = dest_file.stat().st_size
        compression_ratio = patch_size / dest_size if dest_size > 0 else 0
        print(f"  Patch size: {patch_size:,} bytes")
        print(f"  Original size: {dest_size:,} bytes")
        print(f"  Compression ratio: {compression_ratio:.2%}")

    except Exception as e:
        print(f"ERROR creating patch for pair: {src_file.name} -> {dest_file.name}")
        print(f"  {e}")
        return 1

    # Validate reconstruction if requested
    if args.validate:
        print("\nValidating reconstruction...")

        try:
            # Load original destination tensors for comparison
            dest_tensors = load_safetensors(str(dest_file))
            print(f"  Loaded {len(dest_tensors)} tensors from destination file")

            # Apply patch to reconstruct tensors
            reconstructed = tt.apply_patch_from_files(str(src_file), str(out_file))
            print(f"  Applied patch, got {len(reconstructed)} reconstructed tensors")

            # Count data type inferences for summary
            dtype_counts = {'float16': 0, 'float32': 0, 'float64': 0, 'uint8': 0, 'unknown': 0}

            # Convert reconstructed data to dictionary format
            reconstructed_dict = {}

            for name, dtype_str, shape, data_bytes in reconstructed:
                # Handle the data format issues we discovered:
                # 1. dtype_str is "UNKNOWN" - we need to infer the actual type
                # 2. Data appears to be in float16 format for most tensors

                data_size = len(data_bytes)
                expected_elements = np.prod(shape)

                # Try to infer the actual dtype from the data size
                if data_size == expected_elements * 4:
                    # 4 bytes per element = float32
                    inferred_dtype = np.float32
                    dtype_counts['float32'] += 1
                elif data_size == expected_elements * 2:
                    # 2 bytes per element = float16
                    inferred_dtype = np.float16
                    dtype_counts['float16'] += 1
                elif data_size == expected_elements * 8:
                    # 8 bytes per element = float64
                    inferred_dtype = np.float64
                    dtype_counts['float64'] += 1
                elif data_size == expected_elements * 1:
                    # 1 byte per element = uint8
                    inferred_dtype = np.uint8
                    dtype_counts['uint8'] += 1
                else:
                    # Default fallback - assume float32 and handle errors
                    print(f"  WARNING: Cannot infer dtype for '{name}' - data_size={data_size}, expected_elements={expected_elements}")
                    inferred_dtype = np.float32
                    dtype_counts['unknown'] += 1

                try:
                    # Load the data with inferred dtype
                    array = np.frombuffer(bytes(data_bytes), dtype=inferred_dtype).reshape(shape)

                    # If we loaded as float16 but need float32 for comparison, convert
                    if inferred_dtype == np.float16:
                        array = array.astype(np.float32)

                    reconstructed_dict[name] = array

                except ValueError as e:
                    print(f"  ERROR: Cannot reshape tensor '{name}': {e}")
                    print(f"    Data size: {data_size}, Expected shape: {shape}, Inferred dtype: {inferred_dtype}")
                    # Try as flat array
                    try:
                        array = np.frombuffer(bytes(data_bytes), dtype=inferred_dtype)
                        if inferred_dtype == np.float16:
                            array = array.astype(np.float32)
                        reconstructed_dict[name] = array
                        print(f"    Using flat array with {len(array)} elements instead")
                    except Exception as e2:
                        print(f"    Failed to create flat array: {e2}")
                        continue

            # Print dtype inference summary
            print(f"  Data type inference summary:")
            for dtype, count in dtype_counts.items():
                if count > 0:
                    print(f"    {dtype}: {count} tensors")

            # Validate tensor-by-tensor comparison
            validation_success = validate_reconstruction(dest_tensors, reconstructed_dict, args.allow_loss)

            # Compute and compare checksums if requested
            if args.checksum:
                print("\nComputing checksums...")
                original_checksum = compute_tensor_checksum(dest_tensors)
                reconstructed_checksum = compute_tensor_checksum(reconstructed_dict)

                print(f"  Original checksum:     {original_checksum}")
                print(f"  Reconstructed checksum: {reconstructed_checksum}")

                checksum_match = original_checksum == reconstructed_checksum
                if checksum_match:
                    print("  ✓ Checksums match - perfect reconstruction!")
                else:
                    if args.allow_loss:
                        print("  ⚠ Checksums differ - expected with lossy compression")
                    else:
                        print("  ⚠ Checksums differ - this might indicate an issue with lossless reconstruction")

            # Final validation summary
            if validation_success:
                print("\n✓ VALIDATION PASSED: Reconstruction is correct")
                return 0
            else:
                print("\n✗ VALIDATION FAILED: Reconstruction errors detected")
                return 1

        except Exception as e:
            print(f"ERROR during validation: {e}")
            return 1

    return 0


if __name__ == "__main__":
    exit(main())
