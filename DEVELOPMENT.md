# Development Guide for mini-faiss

This guide covers building, testing, and extending mini-faiss from source.

## Project Structure

```
mini_faiss/
├── CMakeLists.txt              # CMake build configuration
├── pyproject.toml              # Python package metadata
├── README.md                   # User documentation
├── DEVELOPMENT.md              # This file
│
├── src/mini_faiss/
│   ├── __init__.py             # Python package initialization
│   ├── _index.hpp              # C++ index classes & kernels (headers + inline impl)
│   └── _core.cpp               # C++ extension + pybind11 bindings
│
├── tests/
│   ├── __init__.py
│   └── test_basic.py           # Pytest test suite
│
└── examples/
    ├── __init__.py
    ├── basic_usage.py          # Usage examples
    └── benchmark.py            # Performance benchmarks
```

## Building from Source

### Prerequisites

```bash
# macOS/Linux
pip install scikit-build-core pybind11 cmake numpy

# Windows
# Same as above, but ensure MSVC or MinGW is installed
```

### Build Steps

```bash
cd mini_faiss
pip install -e .           # Editable install for development
```

Or without pip:

```bash
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --config Release
```

### Optimization Flags

To enable maximum optimization and SIMD:

```bash
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-O3 -march=native" \
      ..
```

This enables:
- `-O3`: Maximum optimization
- `-march=native`: Use all CPU SIMD extensions available on your hardware

## Testing

Run full test suite:

```bash
pytest tests/ -v
```

Run specific test:

```bash
pytest tests/test_basic.py::TestIndexFlatL2::test_search_distances_correct -v
```

Run with coverage:

```bash
pip install pytest-cov
pytest tests/ --cov=mini_faiss
```

### Test Structure

Tests are organized by index type:

- `TestIndexFlatL2`: L2 distance index
  - Basic operations (init, add, search)
  - Correctness (distance computation matches NumPy)
  - Input validation
  - Edge cases

- `TestIndexFlatIP`: Inner product index
  - Similar structure as L2

### Adding New Tests

Example test template:

```python
def test_feature_name(self):
    """Brief description of what is tested."""
    # Arrange: Set up test data
    d = 64
    index = IndexFlatL2(d)
    xb = np.random.randn(100, d).astype("float32")
    index.add(xb)

    # Act: Perform operation
    xq = np.random.randn(5, d).astype("float32")
    distances, indices = index.search(xq, k=10)

    # Assert: Verify results
    assert distances.shape == (5, 10)
    assert indices.shape == (5, 10)
    # Additional assertions...
```

## Examples & Benchmarks

### Run Examples

```bash
python examples/basic_usage.py
```

Shows:
- L2 distance search
- Inner product search
- Batch operations
- Distance verification

### Run Benchmarks

```bash
python examples/benchmark.py
```

Compares:
- mini-faiss vs. NumPy reference implementations
- Different database sizes
- L2 vs. inner product distances

Interprets results:
- Look for consistent speedup (typically 5-10x)
- Benchmark details depend on hardware and compiler

## Code Organization

### C++ Core (`src/mini_faiss/_index.hpp`)

**Classes:**

```cpp
namespace mini_faiss {
  class BaseIndex {
    int d_;                    // Vector dimension
    size_t ntotal_;            // Number of vectors
    virtual void add(...) = 0;
    virtual void search(...) = 0;
  };

  class IndexFlatL2 : public BaseIndex {
    std::vector<float> data_;  // Row-major storage
  };

  class IndexFlatIP : public BaseIndex {
    std::vector<float> data_;  // Row-major storage
  };
}
```

**Distance Functions:**

```cpp
// Compute all-pairs L2 distances
inline void l2_distance_batch(const float* queries, const float* db,
                             size_t nq, size_t nb, int d, float* distances);

// Compute all-pairs inner products
inline void inner_product_batch(const float* queries, const float* db,
                               size_t nq, size_t nb, int d, float* distances);
```

**Top-K Selection:**

```cpp
// Keep k smallest distances (for L2)
inline void select_topk_min(const float* distances, size_t nq, size_t ntotal,
                           int k, float* out_distances, int64_t* out_indices);

// Keep k largest distances (for inner product)
inline void select_topk_max(const float* distances, size_t nq, size_t ntotal,
                           int k, float* out_distances, int64_t* out_indices);
```

### Python Bindings (`src/mini_faiss/_core.cpp`)

Uses pybind11 to expose C++ classes to Python:

```cpp
PYBIND11_MODULE(_core, m) {
  // Bind IndexFlatL2
  py::class_<IndexFlatL2>(m, "IndexFlatL2")
    .def(py::init<int>())
    .def("add", [...])
    .def("search", [...])
    .def("ntotal", &IndexFlatL2::ntotal)
    .def("dimension", &IndexFlatL2::dimension);

  // Bind IndexFlatIP similarly...
}
```

Key patterns:
- Input validation in lambda functions
- NumPy array marshaling with `py::array_t<float>`
- Error handling with `throw std::invalid_argument(...)`

### Python Package (`src/mini_faiss/`)

```python
# __init__.py: Re-exports C++ classes
from ._core import IndexFlatL2, IndexFlatIP
__all__ = ["IndexFlatL2", "IndexFlatIP"]
```

## Performance Tuning

### Profiling

Profile with Python's cProfile:

```bash
python -m cProfile -s cumtime examples/benchmark.py | head -30
```

Profile with perf (Linux):

```bash
perf record -F 99 python examples/benchmark.py
perf report
```

### Common Bottlenecks

1. **Distance computation**: Use `-O3 -march=native` for best SIMD
2. **Top-K selection**: Current heap-based O(N log k) is good for small k
3. **Memory bandwidth**: Consider blocking strategies for very large vectors

### SIMD Considerations

The distance kernels are written to be easily vectorizable by the compiler:

```cpp
for (size_t i = 0; i < nq; ++i) {
    for (size_t j = 0; j < nb; ++j) {
        float dot = 0.0f;
        for (int l = 0; l < d; ++l) {  // <- Inner loop: easily vectorized
            dot += queries[i * d + l] * db[j * d + l];
        }
        distances[i * nb + j] = dot;
    }
}
```

Compiler auto-vectorizes the inner loop to use:
- SSE: 4 floats per operation
- AVX: 8 floats per operation
- AVX-512: 16 floats per operation

To verify vectorization (GCC/Clang):

```bash
g++ -O3 -march=native -fopt-info-vec _core.cpp 2>&1 | grep "vectorized"
```

## Extending mini-faiss

### Adding a New Index Type

Example: Adding `IndexFlatL1` (Manhattan distance):

1. **Add to header** (`_index.hpp`):
   ```cpp
   class IndexFlatL1 : public BaseIndex {
   public:
       explicit IndexFlatL1(int d);
       void add(const float* xb, size_t n) override;
       void search(const float* xq, size_t nq, int k,
                  float* distances, int64_t* indices) const override;
   private:
       std::vector<float> data_;
   };
   ```

2. **Implement in source** (`_core.cpp`):
   ```cpp
   IndexFlatL1::IndexFlatL1(int d) : BaseIndex(d) {}

   void IndexFlatL1::add(const float* xb, size_t n) {
       data_.insert(data_.end(), xb, xb + n * d_);
       ntotal_ += n;
   }
   // ... implement search ...
   ```

3. **Add distance kernel** (`_index.hpp`):
   ```cpp
   inline void l1_distance_batch(...) {
       // Manhattan distance: sum of absolute differences
   }
   ```

4. **Bind to Python** (`_core.cpp`):
   ```cpp
   py::class_<IndexFlatL1>(m, "IndexFlatL1")
       .def(py::init<int>())
       .def("add", ...)
       .def("search", ...)
       ...;
   ```

5. **Add tests** (`tests/test_basic.py`):
   ```python
   class TestIndexFlatL1:
       def test_init(self):
           index = IndexFlatL1(128)
           assert index.dimension() == 128
       # ... more tests ...
   ```

### Adding Custom Distance Function

To support a user-provided distance function:

1. Modify `BaseIndex` to accept a function pointer
2. Pass through to distance kernel
3. Update pybind11 bindings to accept Python callable
4. Example: Custom similarity in DEVELOPMENT_ADVANCED.md (if added)

## Debugging

### Build with Debug Symbols

```bash
cmake -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-g -O0" .
cmake --build .
```

### GDB Debugging

```bash
gdb python
(gdb) run -c "from mini_faiss import IndexFlatL2; ..."
```

### Address Sanitizer

```bash
cmake -DCMAKE_CXX_FLAGS="-fsanitize=address -g" .
cmake --build .
python -c "from mini_faiss import IndexFlatL2; ..."
```

### Common Issues

**"cannot import module"**
- Check build: `python -c "import mini_faiss._core"`
- Verify pybind11 module name matches

**Segmentation fault**
- Use Address Sanitizer or GDB
- Check array bounds in distance kernels
- Verify input dimensions match

**Incorrect results**
- Compare with NumPy reference in test
- Check distance formula
- Verify Top-K selection logic

## Documentation

### Building Docs (if Sphinx added)

```bash
cd docs
make html
open _build/html/index.html
```

### Code Comments

Maintain inline comments for:
- Non-obvious algorithms
- Distance formula explanations
- Memory layout details

Avoid comments for:
- Self-explanatory variable names
- Standard library usage
- Simple control flow

Example good comment:

```cpp
// L2^2 = ||q||^2 - 2*q·db + ||db||^2
// Precompute database norms for O(1) lookup
distances[i * nb + j] = q_norm - 2.0f * dot + db_norms[j];
```

## Release Checklist

Before releasing a new version:

- [ ] All tests pass: `pytest tests/ -v`
- [ ] Benchmarks show expected speedup: `python examples/benchmark.py`
- [ ] Examples run without error: `python examples/basic_usage.py`
- [ ] README updated with new features
- [ ] Version bumped in `pyproject.toml` and `src/mini_faiss/__init__.py`
- [ ] CHANGELOG.md updated
- [ ] Build succeeds on multiple platforms (macOS, Linux, Windows)

## Contributing

When contributing:

1. Fork repository
2. Create feature branch: `git checkout -b feature/your-feature`
3. Write tests first (TDD)
4. Implement feature
5. Ensure all tests pass
6. Commit with clear message
7. Push and create pull request

Code style:
- C++: Follow Google C++ style guide
- Python: Follow PEP 8 with black formatter
- Tests: Descriptive names, clear arrangement

---

**Last updated**: 2024
