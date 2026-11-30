"""Retrieve a human-confirmed local label for review after a server rejection."""
import numpy as np


# A display cutoff for cosine similarity, independent of the model's rejection gate.
MIN_LOCAL_SIMILARITY = 0.8


def match_local_candidates(raw, accepted, samples):
    """Map rejected row indices to suggestions from distinct compatible samples."""
    if not samples:
        return {}
    labels = np.asarray([label for label, _, _ in samples])
    vectors = np.asarray([vector for _, _, vector in samples], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    labels = labels[valid]
    vectors = vectors[valid] / norms[valid, None]
    if not len(vectors):
        return {}
    result = {}
    rejected = np.flatnonzero(~np.asarray(accepted, dtype=bool))
    # Bound the query-by-memory matrix even for users with large review histories.
    batch_size = max(1, min(256, 1_000_000 // len(vectors)))
    for start in range(0, len(rejected), batch_size):
        indices = rejected[start:start + batch_size]
        query = raw[indices]
        cosine = (query / np.linalg.norm(query, axis=1, keepdims=True)) @ vectors.T
        for index, scores in zip(indices, cosine):
            nearest = scores.argmax()
            similarity = scores[nearest]
            if similarity < MIN_LOCAL_SIMILARITY:
                continue
            label = labels[nearest]
            if np.any((labels != label) & np.isclose(scores, similarity, atol=1e-6, rtol=0)):
                continue
            result[index] = dict(name=str(label), source="local_learning", assistive_match=True,
                                 similarity=float(np.clip(similarity, -1, 1)),
                                 support_count=int(np.count_nonzero((labels == label) & (scores >= MIN_LOCAL_SIMILARITY))))
    return result
