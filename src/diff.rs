use pyo3::prelude::*;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::{fs::File, path::Path};

mod io {
    pyo3::import_exception!(io, UnsupportedOperation);
}

use crate::compression;
use crate::tensor_patch::{TensorPatch, TensorPatchFile, TensorPatchView};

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

// TODO: this is messy and does a lot - need to refine

/// Compute the diff between two SafeTensors and write a patch file representing
/// the changes to `out_path`. Returns the same TensorDiff as `resolve_diff`.
pub fn resolve_diff_and_write_patch(
    origin: SafeTensors,
    dest: SafeTensors,
    out_path: &Path,
    allow_lossy: bool,
) -> Result<TensorPatchView, PyErr> {
    let mut changed_tensors: Vec<String> = Vec::new();
    let origin_names: Vec<&String> = origin.names();
    let dest_names: Vec<&String> = dest.names();

    // Check for new tensors in dest
    for name in dest_names.iter() {
        if !origin_names.contains(name) {
            changed_tensors.push(name.to_string());
        } else {
            let origin_tensor = origin.tensor(name).unwrap();
            let dest_tensor = dest.tensor(name).unwrap();

            if origin_tensor.data() != dest_tensor.data() {
                changed_tensors.push(name.to_string());
            }
        }
    }

    let origin_hash = calculate_tensor_hash(&origin);
    let dest_hash = calculate_tensor_hash(&dest);

    // Create the patch file on disk
    let file = File::create(out_path)
        .map_err(|e| std::io::Error::other(format!("failed to create patch file: {}", e)))?;
    let mut tpf = TensorPatchFile::create(file, origin_hash, dest_hash)
        .map_err(|e| std::io::Error::other(format!("failed to create TensorPatchFile: {}", e)))?;

    // For each change, write a patch entry using the destination tensor bytes.
    // Try a simple compression strategy and record the chosen method in the
    // TensorPatch so reads can automatically decompress.
    for name in changed_tensors.iter() {
        if let Ok(dest_tensor) = dest.tensor(name) {
            let data = dest_tensor.data().to_vec();
            let mut candidates: Vec<(String, Vec<u8>)> = Vec::new();
            // raw destination payload
            candidates.push(("raw".to_string(), data.clone()));

            // TODO: tidy this up and simplify gpts logic :/
            // If origin has tensor, try residuals for floating types
            if let Ok(origin_tensor) = origin.tensor(name)
                && let Some(res_bytes) = compression::compute_residual_bytes(
                    origin_tensor.data(),
                    &data,
                    dest_tensor.dtype(),
                )
            {
                candidates.push(("residual".to_string(), res_bytes.clone()));
                // quantize residuals (potentially lossy) only when caller allows lossy compression
                if allow_lossy && let Some(q) = compression::quantize_residual_int8(&res_bytes) {
                    candidates.push(("quant_res8".to_string(), q));
                }
                // sparse encoding: encode only changed elements (lossless)
                if let Some(s) = compression::compute_sparse_bytes(
                    origin_tensor.data(),
                    &data,
                    dest_tensor.dtype(),
                ) {
                    candidates.push(("sparse".to_string(), s));
                }
            }

            // Evaluate payloads (raw, residual, quantized) and their compressed forms
            let is_fp16 = matches!(dest_tensor.dtype(), Dtype::F16);
            let (method_opt, payload) =
                match compression::evaluate_payload_candidates(candidates, is_fp16, allow_lossy) {
                    Ok(pair) => pair,
                    Err(_) => (None, data.clone()),
                };

            let patch = TensorPatch {
                dtype: dest_tensor.dtype(),
                shape: dest_tensor.shape().to_vec(),
                data_offset: 0,
                data_len: payload.len() as u64,
                is_delta: true,
                compression: method_opt.clone(),
            };

            tpf.write_patch(name, patch, &payload).map_err(|e| {
                std::io::Error::other(format!("failed to write patch for {}: {}", name, e))
            })?;
        }
    }
    let tp_view: TensorPatchView = tpf.into_view();
    Ok(tp_view)
}
