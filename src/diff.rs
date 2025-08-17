use std::{collections::HashMap, time::SystemTime, path::Path, fs::File};
use pyo3::prelude::*;
use safetensors::{SafeTensors, Dtype, tensor::TensorView};
use sha2::{Sha256, Digest};

mod io {
    pyo3::import_exception!(io, UnsupportedOperation);
}

use crate::tensor_patch::{TensorPatch, TensorPatchFile};
use crate::compression;
use crate::verification;

#[pyclass]
#[derive(Debug, Clone)]
pub struct TensorDelta {
    pub(crate) dtype: Dtype,
    #[pyo3(get, set)] 
    pub shape: Vec<usize>,
    #[pyo3(get, set)] 
    pub data: Vec<u8>,
    #[pyo3(get, set)] 
    pub compressed: bool,
}

#[pyclass]
pub struct TensorDiff {
    #[pyo3(get, set)] 
    pub timestamp: SystemTime,
    #[pyo3(get, set)]   
    pub changes: HashMap<String, TensorDelta>,
    #[pyo3(get, set)] 
    pub origin_hash: String,
    #[pyo3(get, set)] 
    pub dest_hash: String,
    #[pyo3(get, set)] 
    pub metadata: HashMap<String, String>,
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

/// Compute the diff between two SafeTensors and write a patch file representing
/// the changes to `out_path`. Returns the same TensorDiff as `resolve_diff`.
pub fn resolve_diff_and_write_patch(origin: SafeTensors, dest: SafeTensors, out_path: &Path) -> Result<TensorDiff, PyErr> {
    // Compute diff inline (don't consume dest before writing patches)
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

    let origin_hash = calculate_tensor_hash(&origin);
    let dest_hash = calculate_tensor_hash(&dest);

    let diff = TensorDiff {
        timestamp: SystemTime::now(),
        changes: changes.clone(),
        origin_hash: origin_hash.clone(),
        dest_hash: dest_hash.clone(),
        metadata: HashMap::new(),
    };

    // Create the patch file on disk
    let file = File::create(out_path).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("failed to create patch file: {}", e)))?;
    let mut tpf = TensorPatchFile::create(file, origin_hash, dest_hash).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("failed to create TensorPatchFile: {}", e)))?;

    // For each change, write a patch entry using the destination tensor bytes
    for (name, delta) in changes.iter() {
        if let Ok(dest_tensor) = dest.tensor(name) {
            let data = dest_tensor.data().to_vec();
            let patch = TensorPatch {
                dtype: dest_tensor.dtype(),
                shape: dest_tensor.shape().to_vec(),
                data_offset: 0,
                data_len: data.len() as u64,
                is_delta: true,
            };
            tpf.write_patch(name, patch, &data).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("failed to write patch for {}: {}", name, e)))?;
        }
    }

    Ok(diff)
}


// #[cfg(test)]
// mod tests {
//     use super::*;
//     use std::collections::HashMap;

//     fn create_test_tensor() -> SafeTensors<'static> {
//         let data = vec![0f32, 1.0, 2.0, 3.0];
//         let data_bytes: Vec<u8> = data.iter()
//             .flat_map(|x| x.to_le_bytes())
//             .collect();
        
//         // Create metadata for the tensor
//         let metadata = serde_json::json!({
//             "test_layer": {
//                 "dtype": "F32",
//                 "shape": [2, 2],
//                 "data_offsets": [0, data_bytes.len() as u64]
//             }
//         });

//         // Create the safetensor format
//         let header = serde_json::to_string(&metadata).unwrap();
//         let header_len = header.len() as u64;
        
//         let mut buffer = Vec::new();
//         buffer.extend_from_slice(&header_len.to_le_bytes());
//         buffer.extend_from_slice(header.as_bytes());
//         buffer.extend_from_slice(&data_bytes);
        
//         SafeTensors::deserialize(&buffer).unwrap()
//     }

//     fn create_modified_tensor() -> SafeTensors<'static> {
//         let data = vec![0f32, 1.5, 2.0, 3.5];
//         let data_bytes: Vec<u8> = data.iter()
//             .flat_map(|x| x.to_le_bytes())
//             .collect();
        
//         // Create metadata for the tensor
//         let metadata = serde_json::json!({
//             "test_layer": {
//                 "dtype": "F32",
//                 "shape": [2, 2],
//                 "data_offsets": [0, data_bytes.len() as u64]
//             }
//         });

//         // Create the safetensor format
//         let header = serde_json::to_string(&metadata).unwrap();
//         let header_len = header.len() as u64;
        
//         let mut buffer = Vec::new();
//         buffer.extend_from_slice(&header_len.to_le_bytes());
//         buffer.extend_from_slice(header.as_bytes());
//         buffer.extend_from_slice(&data_bytes);
        
//         SafeTensors::deserialize(&buffer).unwrap()
//     }

//     #[test]
//     fn test_resolve_diff_identical_tensors() {
//         let tensor1 = create_test_tensor();
//         let tensor2 = create_test_tensor();
        
//         let diff = resolve_diff(tensor1, tensor2).unwrap();
//         assert!(diff.changes.is_empty());
//     }

//     #[test]
//     fn test_resolve_diff_modified_tensor() {
//         let tensor1 = create_test_tensor();
//         let tensor2 = create_modified_tensor();
        
//         let diff = resolve_diff(tensor1, tensor2).unwrap();
//         assert_eq!(diff.changes.len(), 1);
//         assert!(diff.changes.contains_key("test_layer"));
//     }

//     #[test]
//     fn test_hash_verification() {
//         let tensor1 = create_test_tensor();
//         let tensor2 = create_modified_tensor();
        
//         let diff = resolve_diff(tensor1.clone(), tensor2.clone()).unwrap();
//         assert_ne!(diff.origin_hash, diff.dest_hash);
        
//         // Verify that the same tensors produce the same hashes
//         let diff2 = resolve_diff(tensor1.clone(), tensor2).unwrap();
//         assert_eq!(diff.origin_hash, diff2.origin_hash);
//         assert_eq!(diff.dest_hash, diff2.dest_hash);
//     }

//     #[test]
//     fn test_metadata_handling() {
//         let tensor1 = create_test_tensor();
//         let tensor2 = create_modified_tensor();
        
//         let diff = resolve_diff(tensor1, tensor2).unwrap();
//         assert!(diff.metadata.is_empty()); // Initially empty
        
//         // TODO: Add tests for metadata manipulation once implemented
//     }
// }
