# Contributing to Safetensor Patch

Thank you for your interest in contributing to Safetensor Patch! This document provides guidelines and best practices for contributing to both the Rust core and Python bindings.

## Project Structure

```
safetensor_patch/
├── src/                    # Rust source code
│   ├── lib.rs             # Main library entry point
│   ├── tensor.rs          # Tensor operations
│   ├── delta.rs           # Delta encoding/decoding
│   ├── patch.rs           # Patch file operations
│   ├── error.rs           # Error types
│   └── python.rs          # Python bindings
├── python/                # Python-specific code
├── tests/                 # Integration tests
├── benches/               # Performance benchmarks
├── Cargo.toml            # Rust package manifest
└── pyproject.toml        # Python package configuration
```

## Development Setup

1. Install development dependencies:
   ```bash
   # Install Rust
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   
   # Install Python dependencies
   pip install maturin pytest black mypy ruff
   ```

2. Build the project:
   ```bash
   maturin develop
   ```

## Coding Standards

### Rust Guidelines

1. **Code Style**
   - Follow Rust style guidelines
   - Use `cargo fmt` before committing
   - Run `cargo clippy` and address warnings

2. **Error Handling**
   - Use the custom `Error` type defined in `error.rs`
   - Prefer `?` operator over `.unwrap()` or `.expect()`
   - Document error conditions in function docs

3. **Testing**
   - Write unit tests for all public functions
   - Include integration tests for main features
   - Use criterion for benchmarking performance-critical code

4. **Documentation**
   - Document all public APIs with rustdoc
   - Include examples in documentation
   - Keep README.md up to date

### Python Guidelines

1. **Code Style**
   - Use Black for formatting
   - Follow PEP 8 guidelines
   - Use type hints and verify with mypy

2. **Testing**
   - Write pytest tests for Python interfaces
   - Test both success and error cases
   - Include doctest examples

## Performance Considerations

1. **Memory Usage**
   - Use memory mapping for large files
   - Implement chunked processing for large tensors
   - Profile memory usage with large models

2. **Parallelization**
   - Use rayon for parallel processing in Rust
   - Keep GIL release points in Python bindings
   - Document thread safety guarantees

## Pull Request Process

1. **Before Submitting**
   - Run all tests: `cargo test && pytest`
   - Format code: `cargo fmt && black .`
   - Run linters: `cargo clippy && ruff check .`
   - Update documentation if needed
   - Add tests for new features

2. **PR Guidelines**
   - Keep changes focused and atomic
   - Include test cases
   - Update CHANGELOG.md
   - Reference related issues

## Release Process

1. Version bump in both:
   - Cargo.toml
   - pyproject.toml

2. Update CHANGELOG.md

3. Create tagged release:
   ```bash
   git tag -a v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
   ```

## Safety and Security

- Handle file operations safely
- Validate all user input
- Use constant-time comparisons for hashes
- Report security issues privately

## Community

- Be respectful and inclusive
- Follow the code of conduct
- Help others learn and grow
- Document decisions and tradeoffs

## Questions?

Feel free to:
- Open an issue for questions
- Join discussions
- Ask for clarification on PRs

Thank you for contributing!
