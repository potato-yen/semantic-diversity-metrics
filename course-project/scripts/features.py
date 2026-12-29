"""TF-IDF and TF-IDF + TruncatedSVD features."""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from common import SVD, TFIDF


def fit_tfidf(texts):
    """Fit TF-IDF on ``texts``; return the fitted vectorizer and the sparse matrix."""
    vectorizer = TfidfVectorizer(**TFIDF, dtype=np.float64)
    return vectorizer, vectorizer.fit_transform(texts)


def fit_svd(matrix):
    """Fit SVD on ``matrix``; return the fitted SVD and the L2-normalized reduced matrix."""
    svd = TruncatedSVD(**SVD)
    return svd, normalize(svd.fit_transform(matrix))


def transform_svd(svd, matrix):
    return normalize(svd.transform(matrix))


def zero_rows(matrix):
    """Count rows whose features are all zero."""
    if hasattr(matrix, "getnnz"):
        return int((matrix.getnnz(axis=1) == 0).sum())
    return int((~np.any(matrix != 0, axis=1)).sum())


def classification_features(train_texts, test_texts, minilm_train=None, minilm_test=None):
    """Build train/test features for one split; transformers see training texts only."""
    vectorizer, train_tfidf = fit_tfidf(train_texts)
    test_tfidf = vectorizer.transform(test_texts)
    svd, train_svd = fit_svd(train_tfidf)
    test_svd = transform_svd(svd, test_tfidf)
    features = {"tfidf": (train_tfidf, test_tfidf), "tfidf_svd": (train_svd, test_svd)}
    if minilm_train is not None:
        features["minilm"] = (minilm_train, minilm_test)
    info = {"vocabulary": len(vectorizer.vocabulary_),
            "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
            "zero_tfidf_train": zero_rows(train_tfidf), "zero_tfidf_test": zero_rows(test_tfidf),
            "fit_rows": {"tfidf": train_tfidf.shape[0], "svd": train_tfidf.shape[0]}}
    return features, vectorizer, info
