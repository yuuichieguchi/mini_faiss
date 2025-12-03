"""
Basic usage example of mini-faiss library.

Demonstrates:
- Creating an index
- Adding vectors
- Searching for nearest neighbors
"""

import numpy as np
from mini_faiss import IndexFlatL2, IndexFlatIP


def example_l2_distance():
    """Example using L2 (squared Euclidean) distance."""
    print("=" * 60)
    print("Example 1: L2 Distance (Squared Euclidean)")
    print("=" * 60)

    # Create index for 256-dimensional vectors
    d = 256
    index = IndexFlatL2(d)

    # Generate random database vectors
    n_db = 10000
    xb = np.random.randn(n_db, d).astype("float32")
    index.add(xb)

    print(f"Indexed {index.ntotal()} vectors of dimension {index.dimension()}")

    # Generate query vectors
    n_query = 5
    xq = np.random.randn(n_query, d).astype("float32")

    # Search for top-10 nearest neighbors
    k = 10
    distances, indices = index.search(xq, k=k)

    print(f"\nSearching {n_query} queries for top-{k} nearest neighbors:")
    print(f"  Distances shape: {distances.shape}")
    print(f"  Indices shape:   {indices.shape}\n")

    # Show results for first query
    print("Results for first query:")
    print("  Index  | L2 Distance")
    print("  " + "-" * 20)
    for i in range(k):
        print(f"  {indices[0, i]:6d} | {distances[0, i]:10.4f}")


def example_inner_product():
    """Example using inner product distance."""
    print("\n" + "=" * 60)
    print("Example 2: Inner Product Distance")
    print("=" * 60)

    # Create index for 128-dimensional vectors
    d = 128
    index = IndexFlatIP(d)

    # Generate random database vectors (typically normalized for cosine similarity)
    n_db = 5000
    xb = np.random.randn(n_db, d).astype("float32")
    # Normalize to unit vectors for cosine similarity
    xb /= np.linalg.norm(xb, axis=1, keepdims=True)
    index.add(xb)

    print(f"Indexed {index.ntotal()} normalized vectors of dimension {index.dimension()}")

    # Generate query vectors (normalized)
    n_query = 3
    xq = np.random.randn(n_query, d).astype("float32")
    xq /= np.linalg.norm(xq, axis=1, keepdims=True)

    # Search for top-5 nearest neighbors
    k = 5
    distances, indices = index.search(xq, k=k)

    print(f"\nSearching {n_query} queries for top-{k} nearest neighbors (cosine similarity):")
    print(f"  Distances shape: {distances.shape}")
    print(f"  Indices shape:   {indices.shape}\n")

    # Show results for first query
    print("Results for first query:")
    print("  Index  | Inner Product (Cosine)")
    print("  " + "-" * 28)
    for i in range(k):
        print(f"  {indices[0, i]:6d} | {distances[0, i]:10.6f}")


def example_batch_operations():
    """Example showing batch operations."""
    print("\n" + "=" * 60)
    print("Example 3: Batch Operations")
    print("=" * 60)

    d = 64
    index = IndexFlatL2(d)

    # Add vectors in multiple batches
    batch_size = 2000
    n_batches = 5

    print(f"Adding {n_batches} batches of {batch_size} vectors each...")
    for i in range(n_batches):
        xb = np.random.randn(batch_size, d).astype("float32")
        index.add(xb)
        print(f"  Batch {i+1}: {index.ntotal()} vectors total")

    # Search on all accumulated vectors
    xq = np.random.randn(2, d).astype("float32")
    distances, indices = index.search(xq, k=20)

    print(f"\nSearched {index.ntotal()} vectors with 2 queries, k=20")
    print(f"Total vectors indexed: {index.ntotal()}")
    print(f"Output shape: {distances.shape}")


def example_distance_verification():
    """Verify that computed distances match manual computation."""
    print("\n" + "=" * 60)
    print("Example 4: Distance Verification")
    print("=" * 60)

    d = 4
    index = IndexFlatL2(d)

    # Simple test vectors
    xb = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
    ], dtype="float32")
    index.add(xb)

    # Query vector
    xq = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")

    distances, indices = index.search(xq, k=3)

    print("Database vectors:")
    for i, v in enumerate(xb):
        print(f"  {i}: {v}")

    print(f"\nQuery vector: {xq[0]}")

    print("\nComputed vs. manual L2 distances:")
    print("  Index | Computed | Manual | Match")
    print("  " + "-" * 35)

    for i in range(3):
        idx = indices[0, i]
        computed = distances[0, i]
        manual = np.sum((xq[0] - xb[idx]) ** 2)
        match = "✓" if np.isclose(computed, manual) else "✗"
        print(f"  {idx}     | {computed:8.4f} | {manual:6.4f} | {match}")


if __name__ == "__main__":
    example_l2_distance()
    example_inner_product()
    example_batch_operations()
    example_distance_verification()
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
