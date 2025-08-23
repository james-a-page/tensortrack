use std::io;
use zstd::bulk::{Compressor, Decompressor};

/// Compresses data using zstd compression
pub fn compress_data(data: &[u8], level: i32) -> io::Result<Vec<u8>> {
    let mut compressor = Compressor::new(level)?;
    compressor.compress(data).map_err(|e| io::Error::other(e))
}

/// Decompresses zstd compressed data
pub fn decompress_data(compressed: &[u8], original_size: usize) -> io::Result<Vec<u8>> {
    let mut decompressor = Decompressor::new()?;
    decompressor.decompress(compressed, original_size).map_err(|e| io::Error::other(e))
}

/// Calculates the optimal compression level based on tensor size and type
pub fn optimal_compression_level(size: usize, is_fp16: bool) -> i32 {
    if size < 1024 * 1024 { // < 1MB
        return 1; // Light compression for small tensors
    }
    if is_fp16 {
        3 // Moderate compression for fp16 tensors
    } else {
        5 // Higher compression for other types
    }
}

/// Try a few compression strategies and pick the smallest payload.
/// Currently this tries no compression and zstd compression and returns
/// (method_name_opt, payload_bytes). `method_name_opt` is None when
/// data is stored uncompressed, or Some("zstd") when compressed.
pub fn choose_best_compression(data: &[u8], is_fp16: bool) -> io::Result<(Option<String>, Vec<u8>)> {
    // Baseline: uncompressed
    let mut best: Vec<u8> = data.to_vec();
    let mut best_method: Option<String> = None;

    // Try zstd
    let level = optimal_compression_level(data.len(), is_fp16);
    match compress_data(data, level) {
        Ok(comp) => {
            if comp.len() < best.len() {
                best = comp;
                best_method = Some("zstd".to_string());
            }
        }
        Err(_) => {
            // Ignore compression errors and keep baseline
        }
    }

    Ok((best_method, best))
}
