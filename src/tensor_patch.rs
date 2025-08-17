use std::io::{self, Read, Write, Seek, SeekFrom};
use std::collections::HashMap;
#[cfg(any(unix, windows))]
use std::fs::File;
use memmap2::MmapMut;
use safetensors::Dtype;
use serde::{Serialize, Deserialize};

const MAGIC_NUMBER: &[u8; 4] = b"TPAT"; // Tensor PATch magic number
const CURRENT_VERSION: u8 = 1;

/// Represents the header of a tensor patch file
#[derive(Debug, Serialize, Deserialize)]
pub struct PatchHeader {
    pub version: u8,
    pub compression: Option<String>,
    pub origin_hash: String,
    pub dest_hash: String,
    pub metadata_len: u64,
    pub data_offset: u64,
}

impl PatchHeader {
    pub fn new(origin_hash: String, dest_hash: String) -> Self {
        Self {
            version: CURRENT_VERSION,
            compression: None,
            origin_hash,
            dest_hash,
            metadata_len: 0,
            data_offset: 0,
        }
    }
}

/// Represents a patch for a single tensor
#[derive(Debug, Clone, serde::Deserialize, Serialize)]
pub struct TensorPatch {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub data_len: u64,
    pub is_delta: bool,
}

/// Main struct for handling tensor patch files
pub struct TensorPatchFile<T: Read + Write + Seek> {
    file: T,
    header: PatchHeader,
    patch_map: std::collections::HashMap<String, TensorPatch>,
    #[cfg(any(unix, windows))]
    mmap: Option<MmapMut>,
}

impl<T: Read + Write + Seek> TensorPatchFile<T> {
    /// Creates a new tensor patch file
    pub fn create(mut file: T, origin_hash: String, dest_hash: String) -> io::Result<Self> {
        // Write magic number
        file.write_all(MAGIC_NUMBER)?;
        
        // Create initial header
        let header = PatchHeader::new(origin_hash, dest_hash);
        
        // Write header as JSON
        let header_json = serde_json::to_vec(&header)?;
        let header_len = header_json.len() as u64;
        file.write_all(&header_len.to_le_bytes())?;
        file.write_all(&header_json)?;
        
        Ok(Self {
            file,
            header,
            patch_map: HashMap::new(),
            #[cfg(any(unix, windows))]
            mmap: None,
        })
    }

    /// Opens an existing tensor patch file
    pub fn open(mut file: T) -> io::Result<Self> {
        // Verify magic number
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if magic != *MAGIC_NUMBER {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid patch file format"));
        }
        
        // Read header length
        let mut header_len_bytes = [0u8; 8];
        file.read_exact(&mut header_len_bytes)?;
        let header_len = u64::from_le_bytes(header_len_bytes);
        
        // Read and parse header
        let mut header_json = vec![0u8; header_len as usize];
        file.read_exact(&mut header_json)?;
        let header: PatchHeader = serde_json::from_slice(&header_json)?;
        
        // Read patch map
        let mut patch_map = HashMap::new();
        if header.metadata_len > 0 {
            // Seek to metadata position
            file.seek(SeekFrom::Start(header.data_offset))?;
            let mut metadata_json = vec![0u8; header.metadata_len as usize];
            file.read_exact(&mut metadata_json)?;
            patch_map = serde_json::from_slice(&metadata_json)?;
        }
        
        Ok(Self {
            file,
            header,
            patch_map,
            mmap: None,
        })
    }

    /// Writes a tensor patch to the file
    pub fn write_patch(&mut self, name: &str, mut patch: TensorPatch, data: &[u8]) -> io::Result<()> {
        // Calculate header size
        let header_json = serde_json::to_vec(&self.header)?;
        let header_size = 4 + 8 + header_json.len() as u64; // magic + len + header
        
        // Calculate where the data should start
        let data_offset = header_size;
        
        // Update patch with correct offset and length
        patch.data_offset = data_offset;
        patch.data_len = data.len() as u64;
        
        // Update patch map
        self.patch_map.insert(name.to_string(), patch);
        
        // Get updated metadata
        let metadata_json = serde_json::to_vec(&self.patch_map)?;
        self.header.metadata_len = metadata_json.len() as u64;
        self.header.data_offset = data_offset + data.len() as u64;
        
        // Write complete file
        self.file.seek(SeekFrom::Start(0))?;
        
        // Write header section
        self.file.write_all(MAGIC_NUMBER)?;
        let header_json = serde_json::to_vec(&self.header)?;
        let header_len = header_json.len() as u64;
        self.file.write_all(&header_len.to_le_bytes())?;
        self.file.write_all(&header_json)?;
        
        // Write data
        self.file.seek(SeekFrom::Start(data_offset))?;
        self.file.write_all(data)?;
        
        // Write metadata
        self.file.write_all(&metadata_json)?;
        
        Ok(())
    }

    /// Reads a tensor patch from the file
    pub fn read_patch(&mut self, name: &str) -> io::Result<(TensorPatch, Vec<u8>)> {
        let patch = self.patch_map.get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Patch not found"))?;
        
        // If memory mapped, use mmap
        if let Some(mmap) = &self.mmap {
            let start = patch.data_offset as usize;
            let end = start + patch.data_len as usize;
            let data = mmap[start..end].to_vec();
            return Ok((patch.clone(), data));
        }
        
        // Otherwise read from file
        self.file.seek(SeekFrom::Start(patch.data_offset))?;
        let mut data = vec![0u8; patch.data_len as usize];
        self.file.read_exact(&mut data)?;
        
        Ok((patch.clone(), data))
    }

    /// Get the header information
    pub fn header(&self) -> &PatchHeader {
        &self.header
    }

    /// Get the list of available patches
    pub fn available_patches(&self) -> Vec<String> {
        self.patch_map.keys().cloned().collect()
    }

    /// Consumes this TensorPatchFile, returning the underlying reader/writer.
    pub fn into_inner(self) -> T {
        self.file
    }
}

#[cfg(any(unix, windows))]
impl TensorPatchFile<std::fs::File> {
    /// Memory maps the patch file for efficient access
    /// Only available for real files (not in-memory buffers)
    pub fn memory_map(&mut self) -> io::Result<()> {
        // Safety: We ensure the file is opened with the correct permissions
        // and handle the case where mmap fails gracefully
        let file = &self.file;
        self.mmap = Some(unsafe { MmapMut::map_mut(file)? });
        Ok(())
    }
}

#[cfg(test)]
mod header_tests {
    use super::*;

    #[test]
    fn test_header_creation() {
        let header = PatchHeader::new(
            "origin123".to_string(),
            "dest456".to_string(),
        );
        
        assert_eq!(header.version, CURRENT_VERSION);
        assert_eq!(header.origin_hash, "origin123");
        assert_eq!(header.dest_hash, "dest456");
        assert_eq!(header.metadata_len, 0);
        assert_eq!(header.data_offset, 0);
        assert!(header.compression.is_none());
    }

    #[test]
    fn test_header_serialization() {
        let header = PatchHeader::new(
            "origin123".to_string(),
            "dest456".to_string(),
        );
        
        let serialized = serde_json::to_string(&header).unwrap();
        let deserialized: PatchHeader = serde_json::from_str(&serialized).unwrap();
        
        assert_eq!(header.version, deserialized.version);
        assert_eq!(header.origin_hash, deserialized.origin_hash);
        assert_eq!(header.dest_hash, deserialized.dest_hash);
    }
}

#[cfg(test)]
mod patch_file_tests {
    use super::*;
    use io::Cursor;

    fn create_test_patch() -> (TensorPatch, Vec<u8>) {
        let patch = TensorPatch {
            dtype: Dtype::F32,
            shape: vec![2, 2],
            data_offset: 0,
            data_len: 16,
            is_delta: true,
        };
        let data = vec![0f32, 1.0, 2.0, 3.0]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        (patch, data)
    }

    #[test]
    fn test_create_new_patch_file() {
        let cursor = Cursor::new(Vec::new());
        let result = TensorPatchFile::create(
            cursor,
            "origin123".to_string(),
            "dest456".to_string(),
        );
        
        assert!(result.is_ok());
        let patch_file = result.unwrap();
        assert_eq!(patch_file.header().origin_hash, "origin123");
        assert_eq!(patch_file.header().dest_hash, "dest456");
    }

    #[test]
    fn test_write_and_read_patch() {
        let cursor = Cursor::new(Vec::new());
        let mut patch_file = TensorPatchFile::create(
            cursor,
            "origin123".to_string(),
            "dest456".to_string(),
        ).unwrap();

        let (patch, data) = create_test_patch();
        let data_copy = data.clone();
        patch_file.write_patch("layer1", patch, &data).unwrap();

        // Read patch and verify
        let (read_patch, read_data) = patch_file.read_patch("layer1").unwrap();
        assert_eq!(read_data, data_copy);
        assert_eq!(read_patch.dtype, Dtype::F32);
        assert_eq!(read_patch.shape, vec![2, 2]);
    }

    #[test]
    fn test_patch_file_format() {
        let cursor = Cursor::new(Vec::new());
        let mut patch_file = TensorPatchFile::create(
            cursor,
            "origin123".to_string(),
            "dest456".to_string(),
        ).unwrap();

        let (patch, data) = create_test_patch();
        patch_file.write_patch("layer1", patch, &data).unwrap();

        // Get the underlying data
        let mut file_data = patch_file.into_inner();
        
        // Verify magic number
        let mut buf: [u8; 4] = [0; 4];
        let _ = file_data.seek(SeekFrom::Start(0));
        let _ = file_data.read_exact(&mut buf);
        assert_eq!(&buf, MAGIC_NUMBER);

        // // Try opening the file
        // let result = TensorPatchFile::open();
        // assert!(result.is_ok());
    }

    #[test]
    fn test_invalid_patch_file() {
        let invalid_data = vec![0u8; 100];
        let cursor = Cursor::new(invalid_data);
        let result = TensorPatchFile::open(cursor);
        assert!(result.is_err());
    }

    #[test]
    fn test_missing_patch() {
        let cursor = Cursor::new(Vec::new());
        let mut patch_file = TensorPatchFile::create(
            cursor,
            "origin123".to_string(),
            "dest456".to_string(),
        ).unwrap();

        let result = patch_file.read_patch("nonexistent");
        assert!(result.is_err());
    }
}

#[cfg(test)]
#[cfg(any(unix, windows))]
mod memory_mapping_tests {
    use super::*;
    use std::fs::File;
    use tempfile::tempdir;

    fn create_test_patch() -> (TensorPatch, Vec<u8>) {
        let patch = TensorPatch {
            dtype: Dtype::F32,
            shape: vec![2, 2],
            data_offset: 0,
            data_len: 16,
            is_delta: true,
        };
        let data = vec![0f32, 1.0, 2.0, 3.0]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        (patch, data)
    }

    #[test]
    fn test_memory_mapping() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.patch");
        let file = File::create(&file_path).unwrap();
        
        // Create initial patch file
        let mut patch_file = TensorPatchFile::create(
            file,
            "origin123".to_string(),
            "dest456".to_string(),
        ).unwrap();

        // Write data
        let (patch, data) = create_test_patch();
        let data_copy = data.clone();
        patch_file.write_patch("layer1", patch, &data).unwrap();
        
        // Flush and close the file by dropping patch_file
        drop(patch_file);
        
        // Reopen file for reading with proper permissions
        let file = File::options()
            .read(true)
            .write(true)
            .open(&file_path)
            .unwrap();
        
        let mut patch_file = TensorPatchFile::open(file).unwrap();
        
        // Test memory mapping
        #[cfg(any(unix, windows))]
        {
            assert!(patch_file.memory_map().is_ok());
            let (_, read_data) = patch_file.read_patch("layer1").unwrap();
            assert_eq!(read_data, data_copy);
        }
    }
}
