"""
Benchmark script for mini-faiss library.

Compares performance of:
- mini-faiss (C++ with SIMD)
- Pure NumPy reference implementation
"""

import time
import numpy as np
from mini_faiss import IndexFlatL2, IndexFlatIP


def numpy_l2_distance(xq, xb):
    """Pure NumPy L2 distance computation (reference implementation)."""
    # Compute squared Euclidean distances
    # ||q - b||^2 = ||q||^2 - 2*q·b + ||b||^2
    xq_norm = np.sum(xq ** 2, axis=1, keepdims=True)  # (nq, 1)
    xb_norm = np.sum(xb ** 2, axis=1, keepdims=True).T  # (1, nb)
    dot_product = np.dot(xq, xb.T)  # (nq, nb)

    distances = xq_norm - 2.0 * dot_product + xb_norm
    return np.clip(distances, 0, None)  # Clip to avoid negative due to numerical errors


def numpy_topk_l2(distances, k):
    """Get top-k smallest values per row."""
    indices = np.argpartition(distances, min(k, distances.shape[1] - 1), axis=1)[:, :k]
    sorted_idx = np.argsort(distances[np.arange(distances.shape[0])[:, None], indices], axis=1)
    indices = indices[np.arange(indices.shape[0])[:, None], sorted_idx]
    values = distances[np.arange(distances.shape[0])[:, None], indices]
    return values, indices


def benchmark_l2():
    """Benchmark L2 distance search."""
    print("\n" + "=" * 70)
    print("Benchmark: L2 Distance Search")
    print("=" * 70)

    configs = [
        {"n": 10000, "d": 128, "nq": 10, "k": 10},
        {"n": 100000, "d": 128, "nq": 10, "k": 10},
        {"n": 100000, "d": 768, "nq": 5, "k": 20},
    ]

    for config in configs:
        n, d, nq, k = config["n"], config["d"], config["nq"], config["k"]

        print(f"\nConfiguration: n={n:6d}, d={d:3d}, nq={nq}, k={k}")
        print("-" * 70)

        # Generate data
        xb = np.random.randn(n, d).astype("float32")
        xq = np.random.randn(nq, d).astype("float32")

        # Mini-FAISS benchmark
        index = IndexFlatL2(d)

        start = time.time()
        index.add(xb)
        add_time = time.time() - start

        start = time.time()
        distances_faiss, indices_faiss = index.search(xq, k)
        search_time = time.time() - start

        print(f"  mini-faiss:")
        print(f"    Add time:    {add_time:10.4f} sec")
        print(f"    Search time: {search_time:10.4f} sec ({nq*n/1e6/search_time:8.1f}M pairs/sec)")

        # NumPy reference benchmark
        start = time.time()
        distances_np = numpy_l2_distance(xq, xb)
        values_np, indices_np = numpy_topk_l2(distances_np, k)
        numpy_search_time = time.time() - start

        print(f"  NumPy reference:")
        print(f"    Search time: {numpy_search_time:10.4f} sec ({nq*n/1e6/numpy_search_time:8.1f}M pairs/sec)")

        # Compute speedup
        speedup = numpy_search_time / search_time
        print(f"  Speedup: {speedup:5.2f}x")

        # Verify correctness (at least for first query)
        # Sort indices to compare since order might differ
        faiss_idx_sorted = np.sort(indices_faiss[0, :])
        numpy_idx_sorted = np.sort(indices_np[0, :])

        if np.array_equal(faiss_idx_sorted, numpy_idx_sorted):
            print(f"  ✓ Results match NumPy (top-k indices consistent)")
        else:
            # Check if distances are very close even if indices differ
            faiss_dist_topk = np.sort(distances_faiss[0, :])
            numpy_dist_topk = np.sort(values_np[0, :])
            if np.allclose(faiss_dist_topk, numpy_dist_topk, rtol=1e-5):
                print(f"  ✓ Results match NumPy (distances consistent)")
            else:
                print(f"  ✗ Results differ from NumPy")


def benchmark_inner_product():
    """Benchmark inner product search."""
    print("\n" + "=" * 70)
    print("Benchmark: Inner Product Search")
    print("=" * 70)

    configs = [
        {"n": 10000, "d": 128, "nq": 10, "k": 10},
        {"n": 100000, "d": 128, "nq": 10, "k": 10},
        {"n": 100000, "d": 768, "nq": 5, "k": 20},
    ]

    for config in configs:
        n, d, nq, k = config["n"], config["d"], config["nq"], config["k"]

        print(f"\nConfiguration: n={n:6d}, d={d:3d}, nq={nq}, k={k}")
        print("-" * 70)

        # Generate normalized data (for cosine similarity)
        xb = np.random.randn(n, d).astype("float32")
        xb /= np.linalg.norm(xb, axis=1, keepdims=True)

        xq = np.random.randn(nq, d).astype("float32")
        xq /= np.linalg.norm(xq, axis=1, keepdims=True)

        # Mini-FAISS benchmark
        index = IndexFlatIP(d)

        start = time.time()
        index.add(xb)
        add_time = time.time() - start

        start = time.time()
        distances_faiss, indices_faiss = index.search(xq, k)
        search_time = time.time() - start

        print(f"  mini-faiss:")
        print(f"    Add time:    {add_time:10.4f} sec")
        print(f"    Search time: {search_time:10.4f} sec ({nq*n/1e6/search_time:8.1f}M pairs/sec)")

        # NumPy reference
        start = time.time()
        distances_np = np.dot(xq, xb.T)  # (nq, n)
        indices_np = np.argsort(-distances_np, axis=1)[:, :k]  # top-k largest
        values_np = np.sort(-distances_np, axis=1)[:, :k]
        values_np = -values_np
        numpy_search_time = time.time() - start

        print(f"  NumPy reference:")
        print(f"    Search time: {numpy_search_time:10.4f} sec ({nq*n/1e6/numpy_search_time:8.1f}M pairs/sec)")

        # Compute speedup
        speedup = numpy_search_time / search_time
        print(f"  Speedup: {speedup:5.2f}x")

        # Verify correctness
        faiss_idx_sorted = np.sort(indices_faiss[0, :])
        numpy_idx_sorted = np.sort(indices_np[0, :])

        if np.array_equal(faiss_idx_sorted, numpy_idx_sorted):
            print(f"  ✓ Results match NumPy (top-k indices consistent)")
        else:
            # Check distances
            faiss_dist_topk = np.sort(distances_faiss[0, :])[::-1]
            numpy_dist_topk = np.sort(values_np[0, :])[::-1]
            if np.allclose(faiss_dist_topk, numpy_dist_topk, rtol=1e-5):
                print(f"  ✓ Results match NumPy (distances consistent)")
            else:
                print(f"  ✗ Results differ from NumPy")


def benchmark_scaling():
    """Benchmark with increasing dataset sizes."""
    print("\n" + "=" * 70)
    print("Benchmark: Scaling with Database Size")
    print("=" * 70)

    d = 256
    nq = 5
    k = 10

    sizes = [1000, 10000, 50000, 100000]

    print(f"Fixed parameters: d={d}, nq={nq}, k={k}")
    print("-" * 70)
    print(f"{'N':>10} | {'mini-faiss':>15} | {'NumPy':>15} | {'Speedup':>8}")
    print("-" * 70)

    for n in sizes:
        xb = np.random.randn(n, d).astype("float32")
        xq = np.random.randn(nq, d).astype("float32")

        # mini-faiss
        index = IndexFlatL2(d)
        index.add(xb)

        start = time.time()
        _, _ = index.search(xq, k)
        faiss_time = time.time() - start

        # NumPy
        start = time.time()
        distances = numpy_l2_distance(xq, xb)
        _, _ = numpy_topk_l2(distances, k)
        numpy_time = time.time() - start

        speedup = numpy_time / faiss_time

        print(f"{n:>10} | {faiss_time:>10.4f} sec | {numpy_time:>10.4f} sec | {speedup:>7.2f}x")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Mini-FAISS Performance Benchmarks")
    print("=" * 70)

    benchmark_l2()
    benchmark_inner_product()
    benchmark_scaling()

    print("\n" + "=" * 70)
    print("Benchmark complete!")
    print("=" * 70)
