"""
Basic tests for mini-faiss library.

Tests verify:
- Index creation and vector addition
- Search functionality
- Distance computation correctness (compared to NumPy)
- Output shapes and dtypes
"""

import numpy as np
import pytest
from mini_faiss import IndexFlatL2, IndexFlatIP


class TestIndexFlatL2:
    """Test suite for IndexFlatL2 (squared Euclidean distance)."""

    def test_init(self):
        """Test index initialization."""
        d = 128
        index = IndexFlatL2(d)
        assert index.dimension() == d
        assert index.ntotal() == 0

    def test_add_single_batch(self):
        """Test adding vectors to index."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(1000, d).astype("float32")
        index.add(xb)

        assert index.ntotal() == 1000

    def test_add_multiple_batches(self):
        """Test adding vectors in multiple batches."""
        d = 32
        index = IndexFlatL2(d)

        xb1 = np.random.randn(500, d).astype("float32")
        xb2 = np.random.randn(500, d).astype("float32")

        index.add(xb1)
        assert index.ntotal() == 500

        index.add(xb2)
        assert index.ntotal() == 1000

    def test_search_shapes(self):
        """Test that search returns correct output shapes."""
        d = 64
        index = IndexFlatL2(d)

        xb = np.random.randn(100, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(5, d).astype("float32")
        distances, indices = index.search(xq, k=10)

        assert distances.shape == (5, 10), f"Expected (5, 10), got {distances.shape}"
        assert indices.shape == (5, 10), f"Expected (5, 10), got {indices.shape}"
        assert distances.dtype == np.float32
        assert indices.dtype == np.int64

    def test_search_distances_correct(self):
        """Test that L2 distances are computed correctly."""
        d = 16
        index = IndexFlatL2(d)

        # Use small, fixed data for verification
        xb = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype="float32")
        index.add(xb)

        xq = np.array([
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype="float32")

        distances, indices = index.search(xq, k=3)

        # Expected L2^2 distances:
        # to [1,0,0,...]: (0.5-1)^2 = 0.25
        # to [0,1,0,...]: (0.5-0)^2 + (0-1)^2 = 0.25 + 1 = 1.25
        # to [0,0,1,...]: (0.5-0)^2 + (0-0)^2 + (0-1)^2 = 0.25 + 1 = 1.25

        # Top-k (k=3) should return all three in order
        expected_distances = np.array([[0.25, 1.25, 1.25]], dtype="float32")
        expected_indices = np.array([[0, 1, 2]], dtype="int64")

        np.testing.assert_array_almost_equal(distances, expected_distances, decimal=5)
        np.testing.assert_array_equal(indices, expected_indices)

    def test_search_indices_in_range(self):
        """Test that search returns valid indices."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(100, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(10, d).astype("float32")
        distances, indices = index.search(xq, k=10)

        # All indices should be in [0, 100)
        assert np.all(indices >= 0)
        assert np.all(indices < 100)

    def test_add_dimension_mismatch(self):
        """Test that adding mismatched dimensions raises error."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(10, d + 1).astype("float32")

        with pytest.raises(ValueError, match="dimension mismatch"):
            index.add(xb)

    def test_search_dimension_mismatch(self):
        """Test that searching with mismatched dimension raises error."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(10, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(5, d + 1).astype("float32")

        with pytest.raises(ValueError, match="dimension mismatch"):
            index.search(xq, k=5)

    def test_search_empty_index(self):
        """Test that searching on empty index raises error."""
        d = 32
        index = IndexFlatL2(d)

        xq = np.random.randn(5, d).astype("float32")

        with pytest.raises(RuntimeError, match="empty"):
            index.search(xq, k=5)

    def test_search_k_exceeds_ntotal(self):
        """Test that k > ntotal raises error."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(5, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(1, d).astype("float32")

        with pytest.raises(ValueError, match="k cannot exceed"):
            index.search(xq, k=10)

    def test_search_k_zero(self):
        """Test that k=0 raises error."""
        d = 32
        index = IndexFlatL2(d)

        xb = np.random.randn(5, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(1, d).astype("float32")

        with pytest.raises(ValueError, match="positive"):
            index.search(xq, k=0)


class TestIndexFlatIP:
    """Test suite for IndexFlatIP (inner product distance)."""

    def test_init(self):
        """Test index initialization."""
        d = 128
        index = IndexFlatIP(d)
        assert index.dimension() == d
        assert index.ntotal() == 0

    def test_add_single_batch(self):
        """Test adding vectors to index."""
        d = 32
        index = IndexFlatIP(d)

        xb = np.random.randn(1000, d).astype("float32")
        index.add(xb)

        assert index.ntotal() == 1000

    def test_search_shapes(self):
        """Test that search returns correct output shapes."""
        d = 64
        index = IndexFlatIP(d)

        xb = np.random.randn(100, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(5, d).astype("float32")
        distances, indices = index.search(xq, k=10)

        assert distances.shape == (5, 10)
        assert indices.shape == (5, 10)
        assert distances.dtype == np.float32
        assert indices.dtype == np.int64

    def test_search_distances_correct(self):
        """Test that inner product distances are computed correctly."""
        d = 16
        index = IndexFlatIP(d)

        # Use orthonormal basis vectors
        xb = np.zeros((3, d), dtype="float32")
        xb[0, 0] = 1.0
        xb[1, 1] = 1.0
        xb[2, 2] = 1.0
        index.add(xb)

        xq = np.zeros((1, d), dtype="float32")
        xq[0, 0] = 1.0

        distances, indices = index.search(xq, k=3)

        # Query [1, 0, 0, ...] dot product with:
        # [1, 0, 0, ...] = 1.0  (best)
        # [0, 1, 0, ...] = 0.0
        # [0, 0, 1, ...] = 0.0

        expected_distances = np.array([[1.0, 0.0, 0.0]], dtype="float32")

        np.testing.assert_array_almost_equal(distances, expected_distances, decimal=5)
        # Best match should be index 0
        assert indices[0, 0] == 0

    def test_search_indices_in_range(self):
        """Test that search returns valid indices."""
        d = 32
        index = IndexFlatIP(d)

        xb = np.random.randn(100, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(10, d).astype("float32")
        distances, indices = index.search(xq, k=10)

        # All indices should be in [0, 100)
        assert np.all(indices >= 0)
        assert np.all(indices < 100)

    def test_add_dimension_mismatch(self):
        """Test that adding mismatched dimensions raises error."""
        d = 32
        index = IndexFlatIP(d)

        xb = np.random.randn(10, d + 1).astype("float32")

        with pytest.raises(ValueError, match="dimension mismatch"):
            index.add(xb)

    def test_search_empty_index(self):
        """Test that searching on empty index raises error."""
        d = 32
        index = IndexFlatIP(d)

        xq = np.random.randn(5, d).astype("float32")

        with pytest.raises(RuntimeError, match="empty"):
            index.search(xq, k=5)

    def test_search_k_exceeds_ntotal(self):
        """Test that k > ntotal raises error."""
        d = 32
        index = IndexFlatIP(d)

        xb = np.random.randn(5, d).astype("float32")
        index.add(xb)

        xq = np.random.randn(1, d).astype("float32")

        with pytest.raises(ValueError, match="k cannot exceed"):
            index.search(xq, k=10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
