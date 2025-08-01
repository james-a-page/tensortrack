use std::path::PathBuf;
use serde::{Serialize, Deserialize};

#[derive(Serialize, Deserialize)]
pub struct PatchFile {
    base_hash: String,
    target_hash: String,
    format_version: String,
    tensors: TensorPatches,
}

#[derive(Serialize, Deserialize)]
pub struct TensorPatches {
    // TODO: Implement tensor patch storage
}
