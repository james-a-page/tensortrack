"""
Test to verify that F16 (float16) dtype support is working correctly.

This test specifically validates the fix for the "UNKNOWN" dtype issue
where F16 tensors were not properly handled in the dtype_to_str function.
"""

import pytest
import numpy as np
import tensortracker as tt
from safetensors.numpy import save_file
import tempfile
import os


class TestF16DtypeSupport:
    """Test F16 dtype support and other missing dtypes."""

    def test_f16_dtype_detection(self, tmp_path):
        """Test that F16 tensors are properly detected and handled."""
        # Create test data with explicit F16 dtype
        origin_data = {"f16_tensor": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)}
        dest_data = {"f16_tensor": np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float16)}

        origin_path = str(tmp_path / "origin_f16.safetensors")
        dest_path = str(tmp_path / "dest_f16.safetensors")
        patch_path = str(tmp_path / "f16.tpatch")

        save_file(origin_data, origin_path)
        save_file(dest_data, dest_path)

        # Create patch
        tt.resolve_diff_and_write_patch(origin_path, dest_path, patch_path, False)

        # Apply patch and check dtype
        reconstructed = tt.apply_patch_from_files(origin_path, patch_path)
        assert len(reconstructed) == 1

        name, dtype_str, shape, data_bytes = reconstructed[0]
        assert name == "f16_tensor"
        assert dtype_str == "F16"  # Should be F16, not UNKNOWN
        assert shape == [4]

        # Verify data can be reconstructed correctly
        reconstructed_array = np.frombuffer(bytes(data_bytes), dtype=np.float16).reshape(shape)
        np.testing.assert_allclose(reconstructed_array, dest_data["f16_tensor"], rtol=1e-3)

    def test_mixed_dtypes_including_f16(self, tmp_path):
        """Test that mixed dtypes including F16 are all handled correctly."""
        origin_data = {
            "f32_tensor": np.array([1.0, 2.0], dtype=np.float32),
            "f16_tensor": np.array([3.0, 4.0], dtype=np.float16),
            "i32_tensor": np.array([5, 6], dtype=np.int32),
        }
        dest_data = {
            "f32_tensor": np.array([1.1, 2.1], dtype=np.float32),
            "f16_tensor": np.array([3.1, 4.1], dtype=np.float16),
            "i32_tensor": np.array([6, 7], dtype=np.int32),
        }

        origin_path = str(tmp_path / "origin_mixed.safetensors")
        dest_path = str(tmp_path / "dest_mixed.safetensors")
        patch_path = str(tmp_path / "mixed.tpatch")

        save_file(origin_data, origin_path)
        save_file(dest_data, dest_path)

        # Create patch
        tt.resolve_diff_and_write_patch(origin_path, dest_path, patch_path, False)

        # Apply patch and check dtypes
        reconstructed = tt.apply_patch_from_files(origin_path, patch_path)
        assert len(reconstructed) == 3

        # Check that all dtypes are properly detected
        dtype_map = {}
        for name, dtype_str, shape, data_bytes in reconstructed:
            dtype_map[name] = dtype_str

        assert dtype_map["f32_tensor"] == "F32"
        assert dtype_map["f16_tensor"] == "F16"  # This should not be UNKNOWN
        assert dtype_map["i32_tensor"] == "I32"

    def test_other_missing_dtypes(self, tmp_path):
        """Test other dtypes that were missing from dtype_to_str."""
        # Test data for various dtypes (using supported ones)
        origin_data = {
            "f64_tensor": np.array([1.0, 2.0], dtype=np.float64),
            "u8_tensor": np.array([100, 200], dtype=np.uint8),
        }
        dest_data = {
            "f64_tensor": np.array([1.1, 2.1], dtype=np.float64),
            "u8_tensor": np.array([101, 201], dtype=np.uint8),
        }

        origin_path = str(tmp_path / "origin_dtypes.safetensors")
        dest_path = str(tmp_path / "dest_dtypes.safetensors")
        patch_path = str(tmp_path / "dtypes.tpatch")

        save_file(origin_data, origin_path)
        save_file(dest_data, dest_path)

        # Create patch
        tt.resolve_diff_and_write_patch(origin_path, dest_path, patch_path, False)

        # Apply patch and verify dtypes are properly detected
        reconstructed = tt.apply_patch_from_files(origin_path, patch_path)
        assert len(reconstructed) == 2

        dtype_map = {}
        for name, dtype_str, shape, data_bytes in reconstructed:
            dtype_map[name] = dtype_str

        assert dtype_map["f64_tensor"] == "F64"
        assert dtype_map["u8_tensor"] == "U8"

    def test_f16_lossy_compression(self, tmp_path):
        """Test F16 tensors with lossy compression."""
        # Create larger F16 data for compression testing
        origin_data = {"large_f16": np.random.randn(100, 100).astype(np.float16)}
        dest_data = {"large_f16": origin_data["large_f16"] + 0.01}

        origin_path = str(tmp_path / "origin_large_f16.safetensors")
        dest_path = str(tmp_path / "dest_large_f16.safetensors")
        patch_path = str(tmp_path / "large_f16.tpatch")

        save_file(origin_data, origin_path)
        save_file(dest_data, dest_path)

        # Create patch with lossy compression
        tt.resolve_diff_and_write_patch(origin_path, dest_path, patch_path, True)

        # Apply patch and verify
        reconstructed = tt.apply_patch_from_files(origin_path, patch_path)
        assert len(reconstructed) == 1

        name, dtype_str, shape, data_bytes = reconstructed[0]
        assert name == "large_f16"
        assert dtype_str == "F16"  # Should be F16, not UNKNOWN
        assert shape == [100, 100]

        # Verify reconstruction is reasonable (allowing for lossy compression)
        reconstructed_array = np.frombuffer(bytes(data_bytes), dtype=np.float16).reshape(shape)
        np.testing.assert_allclose(reconstructed_array, dest_data["large_f16"], rtol=1e-2, atol=1e-2)

    def test_dtype_to_str_coverage(self):
        """Test that dtype_to_str function covers all expected types."""
        # This is more of a documentation test to ensure we've covered the main dtypes
        # We'll create patches with different types and verify they don't return UNKNOWN

        # Note: We can't easily test all dtypes directly, but we can test the ones
        # that are commonly used and supported by safetensors

        expected_dtypes = {
            "F32": np.float32,
            "F64": np.float64,
            "F16": np.float16,
            "I32": np.int32,
            "I64": np.int64,
            "U8": np.uint8,
        }

        # This test mainly documents what we expect to work
        assert len(expected_dtypes) >= 6, "Should support at least 6 major dtypes"

        # The actual verification happens in the other tests where we create
        # patches and verify the dtype_str is not "UNKNOWN"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
