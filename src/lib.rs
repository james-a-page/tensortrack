mod python;
mod diff;

use pyo3::prelude::*;

/// Main Python module
#[pymodule]
fn tensortrack(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register_module(m)?;
    Ok(())
}
