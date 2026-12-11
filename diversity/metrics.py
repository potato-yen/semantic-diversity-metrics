"""The three diversity metrics share one float64 cosine Gram matrix."""

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh

from .settings import EIGENVALUE_ATOL, GRAM_ATOL


def cosine_gram(vectors):
    if vectors.ndim != 2 or vectors.shape[0] < 2:
        raise ValueError("Expected at least two vectors in a two-dimensional array")
    vectors = vectors.astype(np.float64, copy=False)
    product = vectors @ vectors.T
    gram = product.toarray() if sparse.issparse(product) else product
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite cosine Gram matrix")
    if not np.allclose(np.diag(gram), 1.0, atol=GRAM_ATOL, rtol=0):
        raise ValueError("Cosine Gram matrix requires nonzero, L2-normalized rows")
    if not np.allclose(gram, gram.T, atol=GRAM_ATOL, rtol=0):
        raise ValueError("Cosine Gram matrix is asymmetric")
    return gram


def vendi_from_spectrum(eigenvalues):
    if not np.isfinite(eigenvalues).all():
        raise ValueError("Nonfinite eigenvalues of K/n")
    if np.any(eigenvalues < -EIGENVALUE_ATOL):
        raise ValueError(f"K/n is not positive semidefinite: minimum eigenvalue {min(eigenvalues)}")
    positive = eigenvalues[eigenvalues > 0]
    if not positive.size:
        raise ValueError("K/n has no positive eigenvalues")
    probabilities = positive / positive.sum()
    return float(np.exp(-np.dot(probabilities, np.log(probabilities))))


def diversity_scores(vectors):
    gram = cosine_gram(vectors)
    n = len(gram)
    distance = 1.0 - np.clip(gram, -1.0, 1.0)
    pairwise = distance[np.triu_indices(n, k=1)].mean()
    np.fill_diagonal(distance, np.inf)
    nearest = distance.min(axis=1).mean()
    vendi = vendi_from_spectrum(eigvalsh(gram / n))
    return {"pairwise": float(pairwise), "nearest_neighbor": float(nearest), "vendi": vendi}
