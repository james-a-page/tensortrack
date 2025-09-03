use pyo3::{exceptions, prelude::*};
use safetensors::SafeTensors;

use crate::diff::{self};
use crate::tensor_patch::{TensorPatch, TensorPatchFile, TensorPatchView};
use safetensors::Dtype;
use std::collections::HashMap;
use std::fs::File;
use std::io::Cursor;
use std::path::Path;
use tempfile::NamedTempFile;

mod io {
    pyo3::import_exception!(io, FileNotFoundError);
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

/// Convert Dtype enum to string representation
fn dtype_to_str(d: &Dtype) -> &'static str {
    match d {
        Dtype::F32 => "F32",
        Dtype::F64 => "F64",
        Dtype::F16 => "F16",
        Dtype::I32 => "I32",
        Dtype::I64 => "I64",
        Dtype::I8 => "I8",
        Dtype::U32 => "U32",
        Dtype::U64 => "U64",
        Dtype::U16 => "U16",
        Dtype::I16 => "I16",
        Dtype::U8 => "U8",
        _ => "UNKNOWN",
    }
}

/// Helper function to read file path into bytes vector
fn read_bytes_from_path(path: &str) -> PyResult<Vec<u8>> {
    let bytes = std::fs::read(path)
        .map_err(|e| exceptions::PyIOError::new_err(format!("read file error: {}", e)))?;
    Ok(bytes)
}

// ============================================================================
// PATCH CLASS
// ============================================================================

/// Opaque Patch object held in Python. Stores the raw patch bytes and provides
/// convenience methods to inspect and serialize.
#[pyclass]
pub struct Patch {
    data: Vec<u8>,
}

#[pymethods]
impl Patch {
    /// Create a new Patch from raw bytes
    ///
    /// Args:
    ///     data (bytes): Raw patch data
    ///
    /// Returns:
    ///     Patch: New patch object
    #[new]
    #[pyo3(signature = (data))]
    pub fn new(data: Vec<u8>) -> Self {
        Patch { data }
    }

    /// Convert patch to raw bytes
    ///
    /// Returns:
    ///     bytes: Raw patch data
    #[pyo3(signature = ())]
    pub fn to_bytes(&self) -> PyResult<Vec<u8>> {
        Ok(self.data.clone())
    }

    /// Create a Patch from raw bytes (static constructor)
    ///
    /// Args:
    ///     data (bytes): Raw patch data
    ///
    /// Returns:
    ///     Patch: New patch object
    #[staticmethod]
    #[pyo3(signature = (data))]
    pub fn from_bytes(data: Vec<u8>) -> PyResult<Self> {
        Ok(Patch { data })
    }

    /// Inspect patch contents and return metadata view
    ///
    /// Returns:
    ///     TensorPatchView: Contains header and metadata for each tensor patch
    #[pyo3(signature = ())]
    pub fn inspect(&self) -> PyResult<TensorPatchView> {
        inspect_patch_bytes(self.data.clone())
    }
}

// ============================================================================
// PATCH CREATION FUNCTIONS
// ============================================================================

/// Compute a patch file that transforms origin -> dest and write it to disk.
///
/// Args:
///     path_origin (str): Path to origin safetensors file
///     path_dest (str): Path to destination safetensors file
///     out_patch (str): Output path for patch file
///     allow_lossy (bool, optional): Enable lossy quantization for higher compression. Defaults to False.
///
/// When allow_lossy is False (default), quantized lossy candidates are disabled.
/// Set True to allow lossy quantization for higher compression.
#[pyfunction]
#[pyo3(signature = (path_origin, path_dest, out_patch, allow_lossy = false))]
pub fn resolve_diff_and_write_patch(
    path_origin: String,
    path_dest: String,
    out_patch: String,
    allow_lossy: bool,
) -> PyResult<()> {
    let origin_bytes = read_bytes_from_path(&path_origin)?;
    let dest_bytes = read_bytes_from_path(&path_dest)?;

    let origin_tensor = SafeTensors::deserialize(&origin_bytes)
        .map_err(|e| exceptions::PyRuntimeError::new_err(format!("origin deserialize: {}", e)))?;

    let dest_tensor = SafeTensors::deserialize(&dest_bytes)
        .map_err(|e| exceptions::PyRuntimeError::new_err(format!("dest deserialize: {}", e)))?;

    let out_path = std::path::Path::new(&out_patch);
    diff::resolve_diff_and_write_patch(origin_tensor, dest_tensor, out_path, allow_lossy)
        .map(|_d| ())
        .map_err(|e| {
            exceptions::PyRuntimeError::new_err(format!("resolve/write patch failed: {}", e))
        })
}

/// Create an in-memory Patch by diffing two safetensors files.
///
/// Args:
///     path_origin (str): Path to origin safetensors file
///     path_dest (str): Path to destination safetensors file
///
/// Returns:
///     Patch: In-memory patch object containing the diff
///
/// Equivalent to running resolve_diff_and_write_patch on disk and returning
/// the produced patch bytes as a Patch object. Uses lossless compression by default.
#[pyfunction]
#[pyo3(signature = (path_origin, path_dest))]
pub fn create_patch(path_origin: String, path_dest: String) -> PyResult<Patch> {
    // create a uniquely-named temporary file
    let tmp = NamedTempFile::new()
        .map_err(|e| exceptions::PyIOError::new_err(format!("create temp file failed: {}", e)))?;
    let tmp_path = tmp.path().to_owned();

    // call resolve_and_write to write the patch to the temp path
    resolve_diff_and_write_patch(
        path_origin,
        path_dest,
        tmp_path.to_str().unwrap().to_string(),
        false,
    )
    .map_err(|e| exceptions::PyRuntimeError::new_err(format!("resolve/write failed: {}", e)))?;

    // read produced file bytes
    let bytes = std::fs::read(&tmp_path)
        .map_err(|e| exceptions::PyIOError::new_err(format!("read temp patch failed: {}", e)))?;
    // best-effort cleanup
    let _ = std::fs::remove_file(&tmp_path);
    Ok(Patch { data: bytes })
}

// ============================================================================
// PATCH INSPECTION FUNCTIONS
// ============================================================================

/// List available patch names inside a patch file.
///
/// Args:
///     path (str): Path to patch file
///
/// Returns:
///     List[str]: List of tensor names available in the patch file
#[pyfunction]
#[pyo3(signature = (path))]
pub fn available_patches(path: String) -> PyResult<Vec<String>> {
    let p = Path::new(&path);
    let file = File::open(p)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open file error: {}", e)))?;
    let tpf = TensorPatchFile::open(file)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    Ok(tpf.available_patches())
}

/// Inspect a patch file and return header info and available patch names.
///
/// Args:
///     path (str): Path to patch file
///
/// Returns:
///     TensorPatchView: Contains header and metadata map for each tensor patch
#[pyfunction]
#[pyo3(signature = (path))]
pub fn inspect_patch_file(path: String) -> PyResult<TensorPatchView> {
    let p = Path::new(&path);
    let file = File::open(p)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open file error: {}", e)))?;
    let tpf = TensorPatchFile::open(file)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    Ok(tpf.into_view())
}

/// Inspect patch bytes in-memory and return header info and available patch names.
///
/// Args:
///     data (bytes): Raw patch data
///
/// Returns:
///     TensorPatchView: Contains header and metadata map for each tensor patch
#[pyfunction]
#[pyo3(signature = (data))]
pub fn inspect_patch_bytes(data: Vec<u8>) -> PyResult<TensorPatchView> {
    let cursor = Cursor::new(data);
    let tpf = TensorPatchFile::open(cursor)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch bytes error: {}", e)))?;
    Ok(tpf.into_view())
}

// ============================================================================
// PATCH READING FUNCTIONS
// ============================================================================

/// Read a single patch from a patch file.
///
/// Args:
///     path (str): Path to patch file
///     name (str): Name of the tensor patch to read
///
/// Returns:
///     tuple: (dtype_str, shape, data_bytes, is_delta)
///         - dtype_str (str): Data type as string (e.g., "F32", "F64")
///         - shape (List[int]): Tensor dimensions
///         - data_bytes (bytes): Raw tensor data
///         - is_delta (bool): Whether this is a delta patch
#[pyfunction]
#[pyo3(signature = (path, name))]
pub fn read_patch(path: String, name: String) -> PyResult<(String, Vec<usize>, Vec<u8>, bool)> {
    let p = Path::new(&path);
    let file = File::open(p)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open file error: {}", e)))?;
    let mut tpf = TensorPatchFile::open(file)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    let (patch, data) = tpf
        .read_patch(&name)
        .map_err(|e| exceptions::PyIOError::new_err(format!("read patch error: {}", e)))?;
    let dtype_s = dtype_to_str(&patch.dtype).to_string();
    Ok((dtype_s, patch.shape, data, patch.is_delta))
}

/// Read all patches from a patch file.
///
/// Args:
///     path (str): Path to patch file
///
/// Returns:
///     Dict[str, tuple]: Dictionary mapping tensor names to (patch_metadata, patch_bytes)
#[pyfunction]
#[pyo3(signature = (path))]
pub fn read_all_patches(path: String) -> PyResult<HashMap<String, (TensorPatch, Vec<u8>)>> {
    let p = Path::new(&path);
    let file = File::open(p)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open file error: {}", e)))?;
    let mut tpf = TensorPatchFile::open(file)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    let all = tpf
        .read_all_patches()
        .map_err(|e| exceptions::PyIOError::new_err(format!("read_all_patches error: {}", e)))?;

    let mut out: HashMap<String, (TensorPatch, Vec<u8>)> = HashMap::new();
    for (name, (patch, data)) in all.into_iter() {
        out.insert(name, (patch, data));
    }
    Ok(out)
}

/// Read all patch entries from in-memory patch bytes.
///
/// Args:
///     data (bytes): Raw patch data
///
/// Returns:
///     List[tuple]: List of tuples (name, dtype_str, shape, data_bytes, is_delta)
///         - name (str): Tensor name
///         - dtype_str (str): Data type as string
///         - shape (List[int]): Tensor dimensions
///         - data_bytes (bytes): Raw tensor data
///         - is_delta (bool): Whether this is a delta patch
#[pyfunction]
#[pyo3(signature = (data))]
pub fn read_all_patches_bytes(
    data: Vec<u8>,
) -> PyResult<Vec<(String, String, Vec<usize>, Vec<u8>, bool)>> {
    let cursor = Cursor::new(data);
    let mut tpf = TensorPatchFile::open(cursor)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch bytes error: {}", e)))?;
    let all = tpf
        .read_all_patches()
        .map_err(|e| exceptions::PyIOError::new_err(format!("read_all_patches error: {}", e)))?;

    let mut out: Vec<(String, String, Vec<usize>, Vec<u8>, bool)> = Vec::new();
    for (name, (patch, data)) in all.into_iter() {
        let dtype_s = dtype_to_str(&patch.dtype).to_string();
        out.push((name, dtype_s, patch.shape, data, patch.is_delta));
    }
    Ok(out)
}

// ============================================================================
// PATCH APPLICATION FUNCTIONS
// ============================================================================

/// Apply a patch file to an origin safetensors file and return reconstructed tensors.
///
/// Args:
///     origin_path (str): Path to origin safetensors file
///     patch_path (str): Path to patch file
///
/// Returns:
///     List[tuple]: List of tuples (name, dtype_str, shape, data_bytes)
///         - name (str): Tensor name
///         - dtype_str (str): Data type as string
///         - shape (List[int]): Tensor dimensions
///         - data_bytes (bytes): Reconstructed tensor data
///
/// Auto-decodes residual/sparse/quant payloads where possible using origin bytes
/// to reconstruct deltas.
#[pyfunction]
#[pyo3(signature = (origin_path, patch_path))]
pub fn apply_patch_from_files(
    origin_path: String,
    patch_path: String,
) -> PyResult<Vec<(String, String, Vec<usize>, Vec<u8>)>> {
    // Read origin safetensors
    let origin_file = std::fs::read(origin_path)
        .map_err(|e| exceptions::PyIOError::new_err(format!("read origin error: {}", e)))?;
    let origin = SafeTensors::deserialize(&origin_file)
        .map_err(|e| exceptions::PyRuntimeError::new_err(format!("origin deserialize: {}", e)))?;

    // Build a map of tensors from origin
    let mut tensors: std::collections::HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> =
        std::collections::HashMap::new();
    for name in origin.names() {
        if let Ok(view) = origin.tensor(name) {
            tensors.insert(
                name.clone(),
                (view.dtype(), view.shape().to_vec(), view.data().to_vec()),
            );
        }
    }

    // Read patch file and apply changes (auto-decode deltas using origin tensors)
    let p = Path::new(&patch_path);
    let file = File::open(p)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    let mut tpf = TensorPatchFile::open(file)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch file error: {}", e)))?;
    let mut keys: Vec<String> = tpf.available_patches();
    keys.sort();
    for name in keys.into_iter() {
        let origin_bytes_opt = tensors.get(&name).map(|t| t.2.as_slice());
        let (patch, data) = tpf
            .read_and_apply_patch(&name, origin_bytes_opt)
            .map_err(|e| {
                exceptions::PyRuntimeError::new_err(format!("apply patch error: {}", e))
            })?;
        tensors.insert(name, (patch.dtype, patch.shape, data));
    }

    // Convert to Vec for Python
    let mut out: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, (dtype, shape, data)) in tensors.into_iter() {
        out.push((name, dtype_to_str(&dtype).to_string(), shape, data));
    }
    Ok(out)
}

/// Apply a patch (provided as bytes) to an origin safetensors file and return reconstructed tensors.
///
/// Args:
///     origin_path (str): Path to origin safetensors file
///     patch_bytes (bytes): Raw patch data
///
/// Returns:
///     List[tuple]: List of tuples (name, dtype_str, shape, data_bytes)
///         - name (str): Tensor name
///         - dtype_str (str): Data type as string
///         - shape (List[int]): Tensor dimensions
///         - data_bytes (bytes): Reconstructed tensor data
///
/// Auto-decodes deltas where possible using origin tensor data.
#[pyfunction]
#[pyo3(signature = (origin_path, patch_bytes))]
pub fn apply_patch_from_bytes(
    origin_path: String,
    patch_bytes: Vec<u8>,
) -> PyResult<Vec<(String, String, Vec<usize>, Vec<u8>)>> {
    // Read origin safetensors
    let origin_file = std::fs::read(origin_path)
        .map_err(|e| exceptions::PyIOError::new_err(format!("read origin error: {}", e)))?;
    let origin = SafeTensors::deserialize(&origin_file)
        .map_err(|e| exceptions::PyRuntimeError::new_err(format!("origin deserialize: {}", e)))?;

    // Build a map of tensors from origin
    let mut tensors: std::collections::HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> =
        std::collections::HashMap::new();
    for name in origin.names() {
        if let Ok(view) = origin.tensor(name) {
            tensors.insert(
                name.clone(),
                (view.dtype(), view.shape().to_vec(), view.data().to_vec()),
            );
        }
    }

    // Open patch bytes as cursor and read patches (auto-decode)
    let cursor = Cursor::new(patch_bytes);
    let mut tpf = TensorPatchFile::open(cursor)
        .map_err(|e| exceptions::PyIOError::new_err(format!("open patch bytes error: {}", e)))?;
    let mut keys: Vec<String> = tpf.available_patches();
    keys.sort();
    for name in keys.into_iter() {
        let origin_bytes_opt = tensors.get(&name).map(|t| t.2.as_slice());
        let (patch, data) = tpf
            .read_and_apply_patch(&name, origin_bytes_opt)
            .map_err(|e| {
                exceptions::PyRuntimeError::new_err(format!("apply patch error: {}", e))
            })?;
        tensors.insert(name, (patch.dtype, patch.shape, data));
    }

    // Convert to Vec for Python
    let mut out: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, (dtype, shape, data)) in tensors.into_iter() {
        out.push((name, dtype_to_str(&dtype).to_string(), shape, data));
    }
    Ok(out)
}

// ============================================================================
// MODULE REGISTRATION
// ============================================================================

/// Register all Python functions and classes with the module
pub(crate) fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Patch creation functions
    m.add_function(wrap_pyfunction!(resolve_diff_and_write_patch, m)?)?;
    m.add_function(wrap_pyfunction!(create_patch, m)?)?;

    // Patch inspection functions
    m.add_function(wrap_pyfunction!(available_patches, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_patch_file, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_patch_bytes, m)?)?;

    // Patch reading functions
    m.add_function(wrap_pyfunction!(read_patch, m)?)?;
    m.add_function(wrap_pyfunction!(read_all_patches, m)?)?;
    m.add_function(wrap_pyfunction!(read_all_patches_bytes, m)?)?;

    // Patch application functions
    m.add_function(wrap_pyfunction!(apply_patch_from_files, m)?)?;
    m.add_function(wrap_pyfunction!(apply_patch_from_bytes, m)?)?;

    // Classes
    m.add_class::<Patch>()?;
    m.add_class::<TensorPatch>()?;
    m.add_class::<TensorPatchView>()?;

    Ok(())
}
