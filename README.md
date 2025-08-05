# TensorTrack
 
Bit of a dummy project currently.

An optimistic copilot written readme below.. ¯\\_(ツ)_/¯ lets find out if we get there.

##

[![Crates.io](https://img.shields.io/crates/v/tensortrack.svg)](https://crates.io/crates/tensortrack)
[![PyPI](https://img.shields.io/pypi/v/tensortrack.svg)](https://pypi.org/project/tensortrack/)
[![Documentation](https://docs.rs/tensortrack/badge.svg)](https://docs.rs/tensortrack/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://github.com/james-a-page/tensor-track/workflows/CI/badge.svg)](https://github.com/james-a-page/tensor-track/actions)

TensorTrack is a high-performance tool for creating, analyzing, and applying diffs to machine learning model weights stored in the SafeTensors format. It enables efficient version control and weight management for large AI models.

## Features

- 🚀 **Efficient Diffing**: Create compact diffs between model weights
- 🔒 **SafeTensors Native**: Built on the official SafeTensors format for maximum compatibility
- 🔍 **Smart Analysis**: Detailed insights into weight changes
- 📦 **Compression Support**: Optional compression for smaller diff files
- ⚡ **High Performance**: Built in Rust for optimal speed and memory usage
- 🐍 **Python Integration**: Seamless Python bindings via PyO3

## Installation

### Python

```bash
pip install tensortrack
```

### Rust

```bash
cargo add tensortrack
```

## Quick Start

### Python

```python
from tensortrack import TensorDiff

# Create a diff between two models
diff = TensorDiff.create("model_v1.safetensors", "model_v2.safetensors")

# Apply the diff to update a model
diff.apply("model_v1.safetensors", "updated_model.safetensors")

# Analyze changes
changes = diff.analyze()
print(f"Changed tensors: {changes.summary()}")
```

### Rust

```rust
use tensortrack::{TensorDiff, SafeTensors};

// Load models
let model_v1 = SafeTensors::load("model_v1.safetensors")?;
let model_v2 = SafeTensors::load("model_v2.safetensors")?;

// Create diff
let diff = TensorDiff::resolve_diff(model_v1, model_v2)?;

// Save or analyze the diff
diff.save("model_changes.diff")?;
```

## Use Cases

- **Model Version Control**: Track changes between model iterations
- **Distributed Training**: Efficiently share model updates
- **A/B Testing**: Compare different model versions
- **Storage Optimization**: Store model changes instead of full copies
- **Collaborative Development**: Share and merge model improvements

## Architecture

TensorTrack is built with a focus on performance and reliability:

- Core operations implemented in Rust
- Python bindings via PyO3
- Native SafeTensors integration
- SHA-256 verification for data integrity
- Optional zstd compression

## Future Roadmap

- [ ] Bidirectional diff application
- [ ] Distributed diff computation
- [ ] Tensor change visualization
- [ ] Integration with popular ML frameworks
- [ ] Advanced compression strategies
- [ ] Web API for remote operations
- [ ] Git-LFS integration

## Contributing

Contributions are welcome! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details on how to get started.

## Performance

TensorTrack is designed for handling large machine learning models efficiently:

- Minimal memory overhead
- Streaming operations where possible
- Parallel processing capabilities
- Optional compression for storage optimization

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use TensorTrack in your research, please cite:

```bibtex
@software{tensortrack2025,
  title = {TensorTrack: Efficient Model Weight Diffing Tool},
  author = {Page, James},
  year = {2025},
  url = {https://github.com/james-a-page/tensor-track}
}
```

## Support

- 📚 [Documentation](https://docs.rs/tensortrack)
- 🐛 [Issue Tracker](https://github.com/james-a-page/tensor-track/issues)
- 💬 [Discussions](https://github.com/james-a-page/tensor-track/discussions)