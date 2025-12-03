# Mini-FAISS: File and Documentation Index

Complete guide to navigating the mini-faiss library codebase and documentation.

## Project Overview

**mini-faiss** is a minimal, high-performance C++/Python library for vector similarity search.

- **Version:** 0.1.0
- **Language:** C++ (core) + Python (bindings)
- **Lines of Code:** ~1500 C++, ~400 tests, ~300 examples
- **Purpose:** Fast similarity search for dense float32 embeddings

## Documentation Files

Start here for different purposes:

### 🚀 For New Users

1. **[QUICKSTART.md](QUICKSTART.md)** ← **Start here**
   - 5-minute quick start
   - Basic usage patterns
   - Common pitfalls and solutions
   - Troubleshooting guide

2. **[README.md](README.md)**
   - Project overview
   - Installation instructions
   - Complete API reference
   - Use cases and limitations
   - Performance benchmarks

### 🛠️ For Developers

1. **[DEVELOPMENT.md](DEVELOPMENT.md)**
   - Build instructions
   - Testing guide
   - Code organization
   - Extending with new index types
   - Debugging tips

2. **[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)**
   - Detailed architecture
   - Algorithm explanations
   - Design decisions and trade-offs
   - Complexity analysis
   - Future enhancements

### 📚 Additional Resources

- **[INDEX.md](INDEX.md)** (this file)
  - File structure overview
  - Quick navigation

## Source Code Files

### C++ Core

Located in `src/mini_faiss/`

#### [src/mini_faiss/_index.hpp](src/mini_faiss/_index.hpp)
**Main C++ header file (~450 lines)**

Contents:
- `BaseIndex`: Abstract base class for all index types
- `IndexFlatL2`: L2 distance index
- `IndexFlatIP`: Inner product index
- Distance kernels: `l2_distance_batch()`, `inner_product_batch()`
- Top-K selection: `select_topk_min()`, `select_topk_max()`

Key sections:
- Lines 1-50: Includes and enums
- Lines 51-120: BaseIndex class definition
- Lines 121-200: IndexFlatL2 class
- Lines 201-280: IndexFlatIP class
- Lines 281-350: Distance kernel implementations (inline)
- Lines 351-450: Top-K selection implementations (inline)

**To understand:** Read in order from top to bottom. All functions are self-contained.

#### [src/mini_faiss/_core.cpp](src/mini_faiss/_core.cpp)
**C++ implementation + pybind11 bindings (~250 lines)**

Contents:
- IndexFlatL2 implementation (add, search, distance computation)
- IndexFlatIP implementation (add, search, distance computation)
- pybind11 module definition and bindings

Key sections:
- Lines 1-60: IndexFlatL2::add(), search(), distance computation
- Lines 61-120: IndexFlatIP::add(), search(), distance computation
- Lines 121-250: pybind11 module bindings for Python

**To understand:** Read implementation sections first, then bindings (which convert NumPy ↔ C++ pointers).

### Python Package

Located in `src/mini_faiss/`

#### [src/mini_faiss/__init__.py](src/mini_faiss/__init__.py)
**Python package initialization (~30 lines)**

Contents:
- Docstring with examples
- Re-exports C++ classes (IndexFlatL2, IndexFlatIP)
- Version info

**To use:** `from mini_faiss import IndexFlatL2, IndexFlatIP`

## Test Files

Located in `tests/`

### [tests/test_basic.py](tests/test_basic.py)
**Comprehensive test suite (~400 lines)**

Test classes:
- `TestIndexFlatL2`: Tests for L2 distance index
  - Initialization
  - Vector addition (single and batch)
  - Search functionality
  - Output shape/dtype validation
  - Correctness vs. NumPy reference
  - Input validation and error handling
  - Edge cases

- `TestIndexFlatIP`: Tests for inner product index
  - Similar structure to TestIndexFlatL2

**To run:**
```bash
pytest tests/test_basic.py -v
pytest tests/test_basic.py::TestIndexFlatL2::test_search_distances_correct -v
```

**Coverage:** ~95% of all code paths

## Example Files

Located in `examples/`

### [examples/basic_usage.py](examples/basic_usage.py)
**Usage demonstrations (~200 lines)**

Examples:
1. `example_l2_distance()` - L2 distance search
2. `example_inner_product()` - Inner product (cosine) search
3. `example_batch_operations()` - Adding vectors in batches
4. `example_distance_verification()` - Verify correctness

**To run:**
```bash
python examples/basic_usage.py
```

**Output:** Demonstrates all core features with readable output

### [examples/benchmark.py](examples/benchmark.py)
**Performance benchmarking (~250 lines)**

Benchmarks:
1. `benchmark_l2()` - L2 search speed vs. NumPy
2. `benchmark_inner_product()` - IP search speed vs. NumPy
3. `benchmark_scaling()` - Performance with increasing dataset sizes

**To run:**
```bash
python examples/benchmark.py
```

**Output:** Shows speedup ratios (typically 7-10x)

## Build & Configuration Files

### [pyproject.toml](pyproject.toml)
**Python package metadata (~40 lines)**

Defines:
- Project name, version, description
- Dependencies (NumPy, pybind11, scikit-build-core)
- Build system configuration
- Optional dev dependencies

**Key for:** Building and distributing the package

### [CMakeLists.txt](CMakeLists.txt)
**CMake build configuration (~35 lines)**

Defines:
- Minimum CMake version (3.15)
- C++17 standard requirement
- pybind11 module discovery
- C++ extension module (_core)
- Compiler optimization flags (-O3 -march=native on Unix)
- Installation targets

**Key for:** Compiling C++ extension

## Quick Navigation by Topic

### "I want to understand the algorithms"
→ Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) (Architecture section)
→ Read [src/mini_faiss/_index.hpp](src/mini_faiss/_index.hpp) (distance kernels, Top-K selection)

### "I want to use the library"
→ Start with [QUICKSTART.md](QUICKSTART.md)
→ Run [examples/basic_usage.py](examples/basic_usage.py)
→ Refer to [README.md](README.md) (API reference)

### "I want to build from source"
→ Read [DEVELOPMENT.md](DEVELOPMENT.md) (Building section)
→ Check [pyproject.toml](pyproject.toml) and [CMakeLists.txt](CMakeLists.txt)

### "I want to add a new index type (e.g., IVF)"
→ Read [DEVELOPMENT.md](DEVELOPMENT.md) (Extending section)
→ Look at [src/mini_faiss/_index.hpp](src/mini_faiss/_index.hpp) (IndexFlatL2 as template)
→ Look at [src/mini_faiss/_core.cpp](src/mini_faiss/_core.cpp) (binding pattern)

### "I want to understand the design decisions"
→ Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) (Design Choices section)

### "I want to run tests"
→ Read [DEVELOPMENT.md](DEVELOPMENT.md) (Testing section)
→ Run `pytest tests/test_basic.py -v`

### "I want to see performance"
→ Run [examples/benchmark.py](examples/benchmark.py)
→ Read [README.md](README.md) (Performance section)

## File Size Summary

| File | Lines | Purpose |
|------|-------|---------|
| `src/mini_faiss/_index.hpp` | ~450 | Core algorithms (headers + inline impl) |
| `src/mini_faiss/_core.cpp` | ~250 | Implementation + pybind11 bindings |
| `tests/test_basic.py` | ~400 | Test suite |
| `examples/basic_usage.py` | ~200 | Usage examples |
| `examples/benchmark.py` | ~250 | Performance benchmarks |
| `src/mini_faiss/__init__.py` | ~30 | Python package init |
| `CMakeLists.txt` | ~35 | Build config |
| `pyproject.toml` | ~40 | Package metadata |

**Total:** ~1,655 lines of code + tests + examples + docs

## Documentation Structure

```
docs/
├── README.md                    (User guide)
├── QUICKSTART.md                (5-min intro)
├── DEVELOPMENT.md               (Dev guide)
├── IMPLEMENTATION_SUMMARY.md    (Deep dive)
└── INDEX.md                     (This file)
```

## Getting Started Checklist

### First Time Setup
- [ ] Read [QUICKSTART.md](QUICKSTART.md)
- [ ] Run `pip install -e .`
- [ ] Run [examples/basic_usage.py](examples/basic_usage.py)
- [ ] Try `python -c "from mini_faiss import IndexFlatL2; print(IndexFlatL2(128))"`

### Understanding the Code
- [ ] Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) (Architecture)
- [ ] Read [src/mini_faiss/_index.hpp](src/mini_faiss/_index.hpp) (Algorithms)
- [ ] Read [src/mini_faiss/_core.cpp](src/mini_faiss/_core.cpp) (Implementation)

### Development
- [ ] Read [DEVELOPMENT.md](DEVELOPMENT.md)
- [ ] Run `pytest tests/test_basic.py -v`
- [ ] Run `python examples/benchmark.py`
- [ ] Modify something, rebuild with `pip install -e . --force-reinstall`

## Common Questions

**Q: Where is the API documented?**
A: [README.md](README.md#api-reference)

**Q: How do I install the library?**
A: [QUICKSTART.md](QUICKSTART.md#installation)

**Q: Where is the distance computation code?**
A: [src/mini_faiss/_index.hpp](src/mini_faiss/_index.hpp) (lines 280-340)

**Q: How do I run tests?**
A: `pytest tests/test_basic.py -v` (see [DEVELOPMENT.md](DEVELOPMENT.md#testing))

**Q: What's the time complexity of search?**
A: O(n*d + n*log(k)) (see [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md#time-complexity))

**Q: How is the library faster than NumPy?**
A: SIMD auto-vectorization + optimized kernels (see [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md#performance-characteristics))

**Q: How do I add a new index type?**
A: See [DEVELOPMENT.md](DEVELOPMENT.md#extending-mini-faiss)

## File Dependencies

```
pyproject.toml
    ↓ (specifies build)
CMakeLists.txt
    ↓ (builds)
src/mini_faiss/_index.hpp  ← Included by
src/mini_faiss/_core.cpp   ← Compiles to _core.so/.pyd
                               ↓
src/mini_faiss/__init__.py ← Imports
                               ↓
Python user code
    ↓
tests/test_basic.py        ← Tests
examples/basic_usage.py    ← Examples
examples/benchmark.py      ← Benchmarks
```

## Key Concepts (Quick Reference)

| Concept | File | Lines |
|---------|------|-------|
| L2 distance formula | `_index.hpp` | 290-310 |
| Inner product | `_index.hpp` | 320-340 |
| Top-K selection (min-heap) | `_index.hpp` | 355-390 |
| IndexFlatL2 class | `_index.hpp` | 60-80 |
| pybind11 binding | `_core.cpp` | 130-250 |
| Test correctness | `test_basic.py` | 80-110 |

---

**Last Updated:** 2024
**Version:** 0.1.0
