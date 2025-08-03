use std::{time::SystemTime};
use pyo3::prelude::*;
use safetensors::SafeTensors;

#[pyclass]
pub(crate) struct TensorDiff {
    timestamp: SystemTime
} 

pub fn resolve_diff(origin: SafeTensors) -> Result<TensorDiff, PyErr> {
    println!("{:}", origin.len());
    println!("{:#?}", origin.names());

    Ok(TensorDiff { timestamp:SystemTime::now() })
}
