use pyo3::{prelude::*};
use safetensors::SafeTensors;

use crate::diff::{self, TensorDiff};

mod io {
    pyo3::import_exception!(io, FileNotFoundError);
}


/// Apply a patch to a base safetensor file
#[pyfunction]
pub fn hello() -> PyResult<String> {
    // TODO: Implement patch application
    Ok("Hi james".to_string())
}

#[pyfunction]
pub fn resolve_diff(path_origin: String, path_dest: String) -> PyResult<TensorDiff> {
    let origin_file = std::fs::read(path_origin)?;
    let origin_res = SafeTensors::deserialize(&origin_file);

    let dest_file = std::fs::read(path_dest)?;
    let dest_res = SafeTensors::deserialize(&dest_file);

    if let (Ok(origin), Ok(dest)) = (origin_res, dest_res) {
        diff::resolve_diff(origin, dest)
    } else {
        Err(io::FileNotFoundError::new_err("issue reading safe tensor files"))
    }
}


pub(crate) fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(resolve_diff, m)?)?;
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    Ok(())
}
