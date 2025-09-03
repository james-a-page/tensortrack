# TensorTracker Patch Creation and Validation Script

This directory contains an enhanced script for creating, applying, and validating TensorTracker patches between safetensors files.

## Files

- `create_patch.py` - Enhanced patch creation script with reconstruction validation
- `test_patch_script.py` - Comprehensive test suite for the patch script
- `README_patch_script.md` - This documentation file

## Features

The enhanced `create_patch.py` script provides:

1. **Patch Creation** - Creates tensor patches between two safetensors files
2. **Reconstruction Validation** - Applies the patch back to verify correctness
3. **Checksum Verification** - Compares SHA256 checksums of original vs reconstructed tensors
4. **Lossy Compression Support** - Handles both lossless and lossy compression with appropriate validation
5. **Detailed Statistics** - Shows patch sizes and compression ratios
6. **Error Handling** - Comprehensive error reporting and validation

## Usage

### Basic Usage

```bash
python create_patch.py --src origin.safetensors --dest target.safetensors
```

### Full Options

```bash
python create_patch.py \
    --src origin.safetensors \
    --dest target.safetensors \
    --patch output.tpatch \
    --allow_loss \
    --validate \
    --checksum
```

### Command Line Arguments

- `--src` (required) - Source safetensors file path
- `--dest` (required) - Destination safetensors file path  
- `--patch` (optional) - Output patch file path (default: `patch.tpatch`)
- `--allow_loss` - Enable lossy compression for better compression ratios
- `--no-allow_loss` - Force lossless compression (default)
- `--validate` - Enable reconstruction validation (default: enabled)
- `--no-validate` - Skip reconstruction validation
- `--checksum` - Enable checksum comparison (default: enabled)
- `--no-checksum` - Skip checksum comparison

## Validation Process

When validation is enabled, the script performs the following steps:

1. **Create Patch** - Generates a tensor patch from source to destination
2. **Load Original** - Loads the destination tensors as ground truth
3. **Apply Patch** - Applies the patch to the source file to reconstruct tensors
4. **Tensor Comparison** - Compares each reconstructed tensor with the original:
   - Lossless: Uses strict tolerances (rtol=1e-5, atol=1e-8)
   - Lossy: Uses relaxed tolerances (rtol=1e-3, atol=1e-4)
5. **Checksum Verification** - Compares SHA256 checksums of all tensor data
6. **Report Results** - Provides detailed validation results

## Output Example

```
Creating patch from model_v1.safetensors -> model_v2.safetensors
Output patch: model_v1_to_v2.tpatch
Allow lossy compression: False
✓ Patch created successfully: model_v1_to_v2.tpatch
  Patch size: 1,234,567 bytes
  Original size: 5,678,901 bytes
  Compression ratio: 21.75%

Validating reconstruction...
  Loaded 156 tensors from destination file
  Applied patch, got 156 reconstructed tensors
  ✓ Tensor 'model.layers.0.weight' reconstructed correctly
  ✓ Tensor 'model.layers.0.bias' reconstructed correctly
  ... (continues for all tensors)

Computing checksums...
  Original checksum:     a1b2c3d4e5f6789...
  Reconstructed checksum: a1b2c3d4e5f6789...
  ✓ Checksums match - perfect reconstruction!

✓ VALIDATION PASSED: Reconstruction is correct
```

## Lossy Compression

When using `--allow_loss`, the script enables lossy compression which can significantly reduce patch sizes but may introduce small numerical differences:

```bash
# Lossless (exact reconstruction)
python create_patch.py --src model_v1.safetensors --dest model_v2.safetensors --no-allow_loss

# Lossy (smaller patches, slight precision loss)
python create_patch.py --src model_v1.safetensors --dest model_v2.safetensors --allow_loss
```

For lossy compression:
- Validation uses relaxed tolerances appropriate for the expected precision loss
- Checksums will typically differ (this is expected)
- The script reports the magnitude of differences to help assess quality

## Testing

Run the comprehensive test suite:

```bash
python test_patch_script.py
```

The test suite covers:
- Simple float32 tensors
- Mixed data types (float32, float64, int32)
- Large tensors with realistic changes
- Zero-to-nonzero transitions
- Identical tensors (minimal patches)
- Lossy compression scenarios

## Error Handling

The script handles various error conditions:

- Missing input files
- Invalid safetensors files
- Patch creation failures
- Reconstruction mismatches
- Data type inconsistencies
- Shape mismatches

All errors are reported with descriptive messages to aid debugging.

## Dependencies

- `tensortracker` - The core TensorTracker library
- `safetensors` - For loading/saving tensor files
- `numpy` - For tensor operations
- `hashlib` - For checksum computation
- `pathlib` - For file path handling

## Exit Codes

- `0` - Success (patch created and validation passed)
- `1` - Error (patch creation failed or validation failed)

## Integration with Benchmarking

This script is designed to integrate with larger benchmarking workflows:

1. Use it to create patches between model checkpoints
2. Validate that patches preserve model accuracy
3. Compare compression ratios across different scenarios
4. Measure reconstruction performance

The detailed output and structured validation make it suitable for automated testing and continuous integration pipelines.