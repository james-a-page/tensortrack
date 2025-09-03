# TensorTracker Python Integration Tests

This directory contains comprehensive integration tests for TensorTracker's Python API, designed to verify that tensor reconstruction works correctly across different scenarios.

## Test Overview

The integration tests are organized into focused test suites that verify the core functionality while documenting known limitations:

### `test_core_functionality.py`
- **Core tensor reconstruction**: Single tensor patch/apply cycles with various data types
- **File vs memory operations**: Both file-based and in-memory patch operations  
- **Patch inspection**: Metadata extraction and patch content analysis
- **Error handling**: Proper error handling for invalid inputs and edge cases
- **Lossy compression**: Testing both lossless and lossy compression options

### `test_tensor_reconstruction.py` 
- **Extended scenarios**: More complex test cases (some may fail due to current limitations)
- **Multiple tensor types**: Testing various numpy dtypes and tensor shapes
- **Edge cases**: Boundary conditions and stress testing

## Running the Tests

### Prerequisites
Ensure you have the required dependencies:
```bash
# Build and install the Python extension
maturin develop

# Install test dependencies  
pip install pytest numpy safetensors
```

### Running Tests
```bash
# Run all core functionality tests (recommended)
python -m pytest tests/python_integration/test_core_functionality.py -v

# Run with the custom test runner
python tests/python_integration/run_tests.py --verbose

# Run specific test classes
python -m pytest tests/python_integration/test_core_functionality.py::TestCoreFunctionality -v

# Check dependencies only
python tests/python_integration/run_tests.py --check-deps
```

## Test Results Summary

### ✅ **Verified Working Functionality**

1. **Single Tensor Operations**
   - Float32, Int32 tensor patching and reconstruction
   - 1D vectors and 2D matrices
   - Zero-to-nonzero transitions
   - Identical tensor handling

2. **File-based Operations**
   - `resolve_diff_and_write_patch()` → disk-based patch creation
   - `apply_patch_from_files()` → reconstruction from patch files
   - Patch file inspection and metadata extraction

3. **In-memory Operations**
   - `create_patch()` → in-memory patch creation
   - `apply_patch_from_bytes()` → reconstruction from memory
   - `Patch` class methods: `to_bytes()`, `from_bytes()`, `inspect()`

4. **Inspection Functions**
   - `available_patches()` → list tensor names in patch files
   - `inspect_patch_file()` / `inspect_patch_bytes()` → metadata extraction
   - `read_patch()` → individual patch reading

5. **Compression Options**
   - Lossless compression (default)
   - Lossy compression when explicitly enabled

6. **Error Handling**
   - Proper exceptions for invalid files
   - Graceful handling of missing patches
   - File I/O error handling

### ⚠️ **Known Limitations**

1. **Multi-tensor Patches**: Currently have reconstruction issues where tensors may get mixed up or overwritten. Single-tensor patches work reliably.

2. **Complex Tensor Patterns**: Some complex tensor modifications may trigger compression/decompression errors in the underlying Rust implementation.

3. **Large Tensor Stress Testing**: Very large tensors may encounter memory or compression issues.

## API Usage Examples

### Basic Single Tensor Reconstruction
```python
import tensortracker as tt
import numpy as np
from safetensors.numpy import save_file

# Create test data
origin_data = {"weights": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
dest_data = {"weights": np.array([1.1, 2.1, 3.1], dtype=np.float32)}

# Save to files
save_file(origin_data, "origin.safetensors") 
save_file(dest_data, "dest.safetensors")

# Create and apply patch
patch = tt.create_patch("origin.safetensors", "dest.safetensors")
reconstructed = tt.apply_patch_from_bytes("origin.safetensors", patch.to_bytes())

# Extract reconstructed tensor
name, dtype_str, shape, data_bytes = reconstructed[0]
reconstructed_array = np.frombuffer(bytes(data_bytes), dtype=np.float32)

print(f"Original: {dest_data['weights']}")
print(f"Reconstructed: {reconstructed_array}")  
print(f"Match: {np.allclose(reconstructed_array, dest_data['weights'])}")
```

### File-based Patch Operations  
```python
import tensortracker as tt

# Create patch file on disk
tt.resolve_diff_and_write_patch(
    "model_v1.safetensors", 
    "model_v2.safetensors", 
    "v1_to_v2.tpatch",
    allow_lossy=False
)

# Inspect patch contents
patches = tt.available_patches("v1_to_v2.tpatch")
print(f"Available patches: {patches}")

# Apply patch from file
reconstructed = tt.apply_patch_from_files("model_v1.safetensors", "v1_to_v2.tpatch")
print(f"Reconstructed {len(reconstructed)} tensors")
```

### Patch Inspection
```python
import tensortracker as tt

# Inspect patch file metadata
patch_view = tt.inspect_patch_file("model.tpatch")
print(f"Patch metadata: {patch_view}")

# Read individual patches
for patch_name in tt.available_patches("model.tpatch"):
    dtype_str, shape, data_bytes, is_delta = tt.read_patch("model.tpatch", patch_name)
    print(f"{patch_name}: {dtype_str} {shape} ({'delta' if is_delta else 'full'})")
```

### In-memory Patch Operations
```python
import tensortracker as tt

# Create in-memory patch
patch = tt.create_patch("origin.safetensors", "dest.safetensors")
patch_bytes = patch.to_bytes()

# Inspect in-memory
patch_view = tt.inspect_patch_bytes(patch_bytes)
all_patches = tt.read_all_patches_bytes(patch_bytes)

# Apply from memory  
reconstructed = tt.apply_patch_from_bytes("origin.safetensors", patch_bytes)
```

## Test Development Guidelines

### Adding New Tests
1. **Focus on single-tensor scenarios** for reliable functionality testing
2. **Use simple, predictable data patterns** to avoid compression issues
3. **Include both positive and negative test cases**
4. **Document any known limitations** with appropriate skip conditions
5. **Verify both file-based and in-memory operations** where applicable

### Test Data Best Practices
```python
# ✅ Good: Simple, predictable patterns
origin_data = {"layer": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}
dest_data = {"layer": np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float32)}

# ❌ Avoid: Complex patterns that may cause compression issues  
origin_data = {"layer": np.random.randn(100, 100).astype(np.float32)}
dest_data = {"layer": origin_data["layer"] + np.random.randn(100, 100) * 0.001}
```

## Contributing

When adding new tests:

1. **Run existing tests** to ensure no regressions
2. **Test both success and failure scenarios**  
3. **Update this README** if new functionality is covered
4. **Use descriptive test names** that explain what is being tested
5. **Add appropriate pytest markers** for slow or integration tests

## Test Environment

- **Python**: 3.12+ recommended
- **Dependencies**: `numpy`, `safetensors`, `pytest`  
- **Build tool**: `maturin` for building the Rust extension
- **Platform tested**: macOS (should work on Linux/Windows with appropriate dependencies)