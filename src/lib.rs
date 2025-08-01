mod tensor;
mod delta;
mod patch;
mod error;
mod python;

pub use error::Error;
pub type Result<T> = std::result::Result<T, Error>;

use pyo3::prelude::*;

/// Main Python module
#[pymodule]
fn safetensor_patch(_py: Python, m: &PyModule) -> PyResult<()> {
    python::register_module(m)?;
    Ok(())
}
