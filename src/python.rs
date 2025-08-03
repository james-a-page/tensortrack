use pyo3::prelude::*;

/// Create a patch between two safetensor files
#[pyfunction]
pub fn create_patch(base_path: String, target_path: String) -> PyResult<String> {
    // TODO: Implement patch creation
    todo!()
}

/// Apply a patch to a base safetensor file
#[pyfunction]
pub fn apply_patch(base_path: String, patch_path: String, output_path: String) -> PyResult<()> {
    // TODO: Implement patch application
    todo!()
}

/// Apply a patch to a base safetensor file
#[pyfunction]
pub fn hello() -> PyResult<String> {
    // TODO: Implement patch application
    Ok("Hi james".to_string())
}


pub(crate) fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(create_patch, m)?)?;
    m.add_function(wrap_pyfunction!(apply_patch, m)?)?;
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    Ok(())
}
