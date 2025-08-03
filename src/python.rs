use pyo3::{prelude::*};
use safetensors::SafeTensors;

use crate::diff::{self, TensorDiff};

mod io {
    pyo3::import_exception!(io, UnsupportedOperation);
}


/// Apply a patch to a base safetensor file
#[pyfunction]
pub fn hello() -> PyResult<String> {
    // TODO: Implement patch application
    Ok("Hi james".to_string())
}

#[pyfunction]
pub fn diff_playground(path: String) -> PyResult<TensorDiff> {
    let file = std::fs::read(path)?;
    let origin_res = SafeTensors::deserialize(&file);
    let origin;

    if origin_res.is_ok() {
        origin = origin_res.unwrap();
    } else {
        return Err(io::UnsupportedOperation::new_err(""));
    }
    let diff = diff::resolve_diff(origin)?;
    Ok(diff)
}


pub(crate) fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(diff_playground, m)?)?;
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    Ok(())
}
