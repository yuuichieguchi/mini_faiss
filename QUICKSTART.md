# Quick Start Guide for mini-faiss

Get up and running with mini-faiss in 5 minutes.

## Installation

### Option 1: From Source (Development)

```bash
# Clone repository
git clone https://github.com/yourusername/mini-faiss.git
cd mini-faiss

# Install build dependencies
pip install scikit-build-core pybind11 cmake numpy

# Install in editable mode
pip install -e .

# Verify installation
python -c "from mini_faiss import IndexFlatL2; print('Success!')"
```

### Option 2: From PyPI (When Available)

```bash
pip install mini-faiss
```

## Basic Usage

### 1. Create and Populate an Index

```python
import numpy as np
from mini_faiss import IndexFlatL2

# Create index for 768-dimensional embeddings
d = 768
index = IndexFlatL2(d)

# Generate and add vectors (e.g., text embeddings)
n_vectors = 10000
vectors = np.random.randn(n_vectors, d).astype("float32")
index.add(vectors)

print(f"Indexed {index.ntotal()} vectors")  # Output: Indexed 10000 vectors
```

### 2. Search for Similar Vectors

```python
# Create query vectors
n_queries = 5
queries = np.random.randn(n_queries, d).astype("float32")

# Search for top-10 nearest neighbors
distances, indices = index.search(queries, k=10)

print(distances.shape)  # (5, 10)
print(indices.shape)    # (5, 10)

# Results for first query
print(f"Top match index: {indices[0, 0]}")
print(f"Top match distance: {distances[0, 0]}")
```

### 3. Iterate Over Results

```python
for query_idx in range(n_queries):
    print(f"\nQuery {query_idx} top matches:")
    for rank in range(10):
        neighbor_idx = indices[query_idx, rank]
        distance = distances[query_idx, rank]
        print(f"  Rank {rank + 1}: index={neighbor_idx}, L2_distance={distance:.4f}")
```

## Common Patterns

### Pattern 1: Index Real Embeddings

```python
import numpy as np
from mini_faiss import IndexFlatL2

# Load pre-computed embeddings (e.g., from a model)
embeddings = np.load("embeddings.npy")  # Shape: (N, d)

# Create and populate index
index = IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Search for similar embeddings
query = np.load("query_embedding.npy")  # Shape: (1, d)
distances, indices = index.search(query, k=5)

# Get results
result_indices = indices[0]
print(f"Most similar: {result_indices[0]}")
```

### Pattern 2: Cosine Similarity (Inner Product)

For cosine similarity, use normalized vectors with `IndexFlatIP`:

```python
from mini_faiss import IndexFlatIP

# Normalize vectors to unit length (for cosine similarity)
embeddings = np.random.randn(10000, 768).astype("float32")
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

index = IndexFlatIP(768)
index.add(embeddings)

# Search (higher distance = more similar for inner product)
query = np.random.randn(1, 768).astype("float32")
query /= np.linalg.norm(query)

distances, indices = index.search(query, k=10)
print(f"Similarity scores: {distances[0]}")  # Range: [-1, 1] for normalized
```

### Pattern 3: Batch Search

```python
# Index multiple batches of vectors
index = IndexFlatL2(d)

for batch in chunks(all_vectors, size=1000):
    index.add(batch)

# Search efficiently across all vectors
results = index.search(queries, k=10)
```

### Pattern 4: Incremental Indexing

```python
index = IndexFlatL2(d)

# Add vectors as they arrive
for vector_batch in data_stream:
    index.add(vector_batch)

    # Can search anytime
    if len(some_query):
        distances, indices = index.search(some_query, k=5)
```

## Index Types

### IndexFlatL2 (Squared Euclidean Distance)

```python
from mini_faiss import IndexFlatL2

index = IndexFlatL2(d=768)
index.add(vectors)
distances, indices = index.search(queries, k=10)

# distances[i, j] = ||query[i] - vector[indices[i, j]]||^2
```

**Use when:** L2 distance is appropriate (default choice)

### IndexFlatIP (Inner Product)

```python
from mini_faiss import IndexFlatIP

index = IndexFlatIP(d=768)
index.add(vectors)
distances, indices = index.search(queries, k=10)

# distances[i, j] = query[i] · vector[indices[i, j]]
```

**Use when:**
- Computing cosine similarity (with normalized vectors)
- Working with inner product-based losses
- Faster than L2 (no norm computation)

## Output Format

### `distances` Array

- **Shape:** `(n_queries, k)`
- **Dtype:** `float32`
- **Meaning (IndexFlatL2):** Squared Euclidean distances (smaller = more similar)
- **Meaning (IndexFlatIP):** Inner product scores (larger = more similar)

### `indices` Array

- **Shape:** `(n_queries, k)`
- **Dtype:** `int64`
- **Meaning:** Index of each neighbor in the database (0-based)

## Troubleshooting

### "IndexFlatL2 not found" Error

```
ImportError: cannot import name 'IndexFlatL2'
```

**Solution:** Rebuild library:
```bash
pip install -e . --force-reinstall
```

### "Dimension mismatch" Error

```python
# ✗ Wrong: dimension mismatch
index = IndexFlatL2(d=768)
vectors = np.random.randn(100, 512)  # Wrong dimension!
index.add(vectors)  # Error!

# ✓ Correct: matching dimensions
index = IndexFlatL2(d=768)
vectors = np.random.randn(100, 768)  # Correct dimension
index.add(vectors)
```

### "k exceeds number of vectors" Error

```python
# ✗ Wrong: k > n
index = IndexFlatL2(d=768)
index.add(np.random.randn(10, 768))
distances, indices = index.search(query, k=20)  # k=20 > n=10, Error!

# ✓ Correct: k <= n
distances, indices = index.search(query, k=5)  # k=5 <= n=10
```

## Performance Tips

### 1. Use Float32 (Required)

```python
# ✓ Correct
vectors = np.random.randn(N, d).astype("float32")
index.add(vectors)

# ✗ Wrong: will be slow/fail
vectors = np.random.randn(N, d).astype("float64")
```

### 2. Batch Operations

```python
# ✓ Better: add in batches
for batch in chunks(vectors, size=1000):
    index.add(batch)

# Also ok: add all at once
index.add(vectors)
```

### 3. Reuse Index for Multiple Searches

```python
# ✓ Good: build once, search many times
index = IndexFlatL2(d)
index.add(vectors)

for query in query_stream:
    distances, indices = index.search(query, k=10)
```

### 4. Optimize Compilation

```bash
# ✓ Build with optimization flags
CXXFLAGS="-O3 -march=native" pip install -e .
```

## Examples

### Example 1: Text Similarity

```python
import numpy as np
from mini_faiss import IndexFlatL2

# Load text embeddings (e.g., from sentence-transformers)
embeddings = np.load("text_embeddings.npy")  # (N, 384)

# Index
index = IndexFlatL2(384)
index.add(embeddings)

# Query
query_text = "machine learning"
query_embedding = model.encode(query_text).astype("float32").reshape(1, -1)

distances, indices = index.search(query_embedding, k=5)

print("Most similar texts:")
for rank, idx in enumerate(indices[0]):
    print(f"  {rank + 1}. Text {idx} (distance: {distances[0, rank]:.4f})")
```

### Example 2: Image Similarity

```python
from mini_faiss import IndexFlatIP
import numpy as np

# Load image embeddings (e.g., from ResNet)
embeddings = np.load("image_embeddings.npy")  # (N, 2048)

# Normalize for cosine similarity
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

# Index
index = IndexFlatIP(2048)
index.add(embeddings)

# Query
query_image = "cat.jpg"
query_embedding = model(query_image).astype("float32").reshape(1, -1)
query_embedding /= np.linalg.norm(query_embedding)

distances, indices = index.search(query_embedding, k=10)

print(f"Top match: image_{indices[0, 0]}")
```

### Example 3: Recommendation

```python
from mini_faiss import IndexFlatL2
import numpy as np

# User embeddings from collaborative filtering
user_embeddings = np.load("user_embeddings.npy")  # (n_users, 128)
item_embeddings = np.load("item_embeddings.npy")  # (n_items, 128)

# Build index of items
index = IndexFlatL2(128)
index.add(item_embeddings)

# Find similar items to user preferences
user_id = 42
user_embedding = user_embeddings[user_id]

distances, indices = index.search(user_embedding.reshape(1, -1), k=10)

print(f"Recommended items for user {user_id}:")
for rank, item_id in enumerate(indices[0]):
    print(f"  {rank + 1}. Item {item_id}")
```

## API Cheat Sheet

```python
from mini_faiss import IndexFlatL2, IndexFlatIP

# Create index
index_l2 = IndexFlatL2(d=768)
index_ip = IndexFlatIP(d=768)

# Add vectors (N × d)
index_l2.add(vectors)

# Search (nq × d queries, returns top k)
distances, indices = index_l2.search(queries, k=10)

# Metadata
print(index_l2.dimension())  # d
print(index_l2.ntotal())     # Number of vectors indexed
```

## Next Steps

1. **Read examples:** `examples/basic_usage.py`, `examples/benchmark.py`
2. **Run tests:** `pytest tests/`
3. **Check API:** `help(IndexFlatL2)`
4. **Explore docs:** `README.md`, `DEVELOPMENT.md`, `IMPLEMENTATION_SUMMARY.md`

---

**Happy searching!** 🔍
