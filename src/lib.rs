mod python;

use pyo3::prelude::*;

/// Main Python module
#[pymodule]
fn tensortrack(_py: Python, m: &PyModule) -> PyResult<()> {
    python::register_module(m)?;
    Ok(())
}
