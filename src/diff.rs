use std::{time::SystemTime};
use pyo3::prelude::*;
use safetensors::SafeTensors;
mod io {
    pyo3::import_exception!(io, UnsupportedOperation);
}

#[pyclass]
pub(crate) struct TensorDiff {
    timestamp: SystemTime
} 

pub fn resolve_diff(origin: SafeTensors, dest: SafeTensors) -> Result<TensorDiff, PyErr> {
    println!("{:}", origin.len());
    println!("{:#?}", origin.names());

    Ok(TensorDiff { timestamp:SystemTime::now() })
}

