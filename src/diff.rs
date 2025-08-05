use std::{collections::HashMap, time::SystemTime};
use pyo3::prelude::*;
use safetensors::{SafeTensors, Dtype, tensor::TensorView};
use sha2::{Sha256, Digest};

mod io {
    pyo3::import_exception!(io, UnsupportedOperation);
}

#[pyclass]
#[derive(Debug, Clone)]
pub(crate) struct TensorDelta {
    dtype: Dtype,
    #[pyo3(get, set)] 
    shape: Vec<usize>,
    #[pyo3(get, set)] 
    data: Vec<u8>,
    #[pyo3(get, set)] 
    compressed: bool,
}

#[pyclass]
pub(crate) struct TensorDiff {
    #[pyo3(get, set)] 
    timestamp: SystemTime,
    #[pyo3(get, set)]   
    changes: HashMap<String, TensorDelta>,
    #[pyo3(get, set)] 
    origin_hash: String,
    #[pyo3(get, set)] 
    dest_hash: String,
    #[pyo3(get, set)] 
    metadata: HashMap<String, String>,
}

fn calculate_tensor_hash(tensor: &SafeTensors) -> String {
    let mut hasher = Sha256::new();
    let mut tensor_names = tensor.names();
    tensor_names.sort();
    for name in tensor_names {
        if let Ok(view) = tensor.tensor(name) {
            hasher.update(view.data());
        }
    }
    format!("{:x}", hasher.finalize())
}

pub fn resolve_diff(origin: SafeTensors, dest: SafeTensors) -> Result<TensorDiff, PyErr> {
    let mut changes = HashMap::new();
    let origin_names: Vec<&String> = origin.names();
    let dest_names: Vec<&String> = dest.names();

    // Check for changes in existing tensors
    for name in origin_names.iter() {
        if dest_names.contains(name) {
            let origin_tensor = origin.tensor(name).unwrap();
            let dest_tensor = dest.tensor(name).unwrap();
            
            if origin_tensor.data() != dest_tensor.data() {
                changes.insert(name.to_string(), TensorDelta {
                    dtype: dest_tensor.dtype(),
                    shape: dest_tensor.shape().to_vec(),
                    data: dest_tensor.data().to_vec(),
                    compressed: false,
                });
            }
        }
    }

    // Check for new tensors in dest
    for name in dest_names.iter() {
        if !origin_names.contains(name) {
            let dest_tensor = dest.tensor(name).unwrap();
            changes.insert(name.to_string(), TensorDelta {
                dtype: dest_tensor.dtype(),
                shape: dest_tensor.shape().to_vec(),
                data: dest_tensor.data().to_vec(),
                compressed: false,
            });
        }
    }

    Ok(TensorDiff {
        timestamp: SystemTime::now(),
        changes,
        origin_hash: calculate_tensor_hash(&origin),
        dest_hash: calculate_tensor_hash(&dest),
        metadata: HashMap::new(),
    })
}

