"""Task-wide HDBSCAN grouping of rejected crops; never changes species or gates.

Representatives are target tracks, with byte-identical crop aliases collapsed
across input directories. Saved JSON metadata is sufficient to reopen a task:
there is no UI-triggered clustering and no partitioning at API page boundaries.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
import math

import numpy as np

from .vectors import unit as _unit

MIN_CLUSTER_SIZE = 5
MIN_SAMPLES = 3
PCA_DIMENSIONS = 32
ALGORITHM_VERSION = 1
MERGE_SIMILARITY_1X = 0.75
MERGE_SIMILARITY_PARTZOOM = 0.55
SEMANTIC_DOMINANT_THRESHOLD = 0.70
NOISE_KNN_K = 5
NOISE_KNN_MIN_VOTE_FRAC = 0.60
NOISE_KNN_SIMILARITY_1X = 0.75
NOISE_KNN_SIMILARITY_PARTZOOM = 0.70
_UNKNOWN_PRED_LABELS = frozenset({"", "unknown", "unknow", "拒识/unknown", "无", "空"})


class ClusteringCancelled(RuntimeError):
    pass


def _check_cancelled(callback):
    if callback is not None and callback():
        raise ClusteringCancelled("rejection clustering cancelled")


def _clean_pred(value) -> str:
    text = str(value or "").strip()
    return "" if text.casefold() in _UNKNOWN_PRED_LABELS else text


def _cluster_pred_stats(indices, unit_preds):
    known = [unit_preds[j] for j in indices if unit_preds[j]]
    if not known:
        return "", 0.0, 0
    dom_sp, dom_cnt = Counter(known).most_common(1)[0]
    return dom_sp, dom_cnt / len(known), len(known)


def _merge_clusters_complete(labels, strengths, *, clustering_reps, distances, unit_preds, merge_similarity, is_cancelled):
    cids = sorted({int(x) for x in labels if x >= 0})
    if len(cids) < 2:
        return labels, strengths
    _check_cancelled(is_cancelled)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    members = [np.flatnonzero(labels == c) for c in cids]
    k = len(cids)
    if distances is not None:
        dc = np.zeros((k, k), dtype=np.float64)
        for a in range(k):
            ia = members[a]
            for b in range(a + 1, k):
                val = float(distances[np.ix_(ia, members[b])].mean())
                dc[a, b] = dc[b, a] = val
    else:
        centroids = np.stack([_unit(clustering_reps[m].mean(axis=0)) for m in members]).astype(np.float32)
        sim = (centroids @ centroids.T).astype(np.float64)
        dc = np.clip(1.0 - sim, 0.0, 2.0)
        dc = 0.5 * (dc + dc.T)
        np.fill_diagonal(dc, 0.0)

    if unit_preds is not None:
        stats = [_cluster_pred_stats(m, unit_preds) for m in members]
        for a in range(k):
            dom_a, share_a, cnt_a = stats[a]
            if cnt_a == 0 or share_a < SEMANTIC_DOMINANT_THRESHOLD:
                continue
            for b in range(a + 1, k):
                dom_b, share_b, cnt_b = stats[b]
                if cnt_b > 0 and share_b >= SEMANTIC_DOMINANT_THRESHOLD and dom_a != dom_b:
                    dc[a, b] = dc[b, a] = 2.0

    dc = np.clip(dc, 0.0, 2.0)
    np.fill_diagonal(dc, 0.0)
    groups = fcluster(linkage(squareform(dc, checks=False), method="complete"),
                      t=max(0.0, 1.0 - merge_similarity), criterion="distance")
    cid_to_group = {c: int(g) - 1 for c, g in zip(cids, groups)}
    out_labels = np.full_like(labels, -1)
    for j, lbl in enumerate(labels):
        if lbl >= 0:
            out_labels[j] = cid_to_group[int(lbl)]
    return out_labels, strengths


def _semantic_split_clusters(labels, strengths, *, unit_preds, min_cluster_size=MIN_CLUSTER_SIZE,
                             dominant_threshold=SEMANTIC_DOMINANT_THRESHOLD):
    if unit_preds is None:
        return labels, strengths
    out_labels = np.full_like(labels, -1)
    out_strengths = np.zeros_like(strengths)
    next_id = 0
    for c in sorted({int(x) for x in labels if x >= 0}):
        indices = np.flatnonzero(labels == c)
        _, dom_share, known_cnt = _cluster_pred_stats(indices, unit_preds)
        if known_cnt < min_cluster_size or dom_share >= dominant_threshold:
            out_labels[indices] = next_id
            out_strengths[indices] = strengths[indices]
            next_id += 1
            continue
        by_pred = defaultdict(list)
        for j in indices:
            by_pred[unit_preds[int(j)]].append(int(j))
        for pred_name in sorted(by_pred):
            if not pred_name:
                continue
            sub = by_pred[pred_name]
            if len(sub) >= min_cluster_size:
                out_labels[sub] = next_id
                out_strengths[sub] = strengths[sub]
                next_id += 1
    return out_labels, out_strengths


def _absorb_noise_knn(labels, strengths, *, clustering_reps, distances, unit_preds, tau_knn, is_cancelled):
    noise_idx = np.flatnonzero(labels < 0)
    clustered_idx = np.flatnonzero(labels >= 0)
    if len(noise_idx) == 0 or len(clustered_idx) == 0:
        return labels, strengths
    out_labels = labels.copy()
    out_strengths = strengths.copy()
    c_labels = labels[clustered_idx]
    kk = min(NOISE_KNN_K, len(clustered_idx))
    min_votes = int(math.ceil(kk * NOISE_KNN_MIN_VOTE_FRAC - 1e-12))

    cluster_dom = {}
    if unit_preds is not None:
        for c in sorted({int(x) for x in c_labels}):
            dom_sp, share, cnt = _cluster_pred_stats(np.flatnonzero(labels == c), unit_preds)
            if cnt > 0 and share >= SEMANTIC_DOMINANT_THRESHOLD:
                cluster_dom[c] = dom_sp

    chunk = 512
    for begin in range(0, len(noise_idx), chunk):
        _check_cancelled(is_cancelled)
        batch = noise_idx[begin:begin + chunk]
        if distances is not None:
            sim_nc = 1.0 - distances[np.ix_(batch, clustered_idx)]
        else:
            sim_nc = (clustering_reps[batch] @ clustering_reps[clustered_idx].T).astype(np.float32)
        if kk < len(clustered_idx):
            topk_pos = np.argpartition(-sim_nc, kk - 1, axis=1)[:, :kk]
        else:
            topk_pos = np.broadcast_to(np.arange(kk), (len(batch), kk))
        for row_i, u in enumerate(batch):
            pos = topk_pos[row_i]
            nbr_lbls = c_labels[pos]
            nbr_sims = sim_nc[row_i, pos]
            win_c, win_cnt = Counter(nbr_lbls.tolist()).most_common(1)[0]
            if win_cnt < min_votes:
                continue
            mean_sim = float(nbr_sims[nbr_lbls == win_c].mean())
            if mean_sim < tau_knn:
                continue
            if unit_preds is not None and unit_preds[int(u)]:
                dom_sp = cluster_dom.get(int(win_c))
                if dom_sp and unit_preds[int(u)] != dom_sp:
                    continue
            out_labels[int(u)] = int(win_c)
            out_strengths[int(u)] = float(np.clip(mean_sim, 0.0, 1.0))
    return out_labels, out_strengths


def cluster_rejections(features, observation_ids, cameras, tracks, contents, *,
                       model_fingerprint, scope_id="", is_cancelled=None, part_views=None,
                       predicted_species=None, semantic_features=None):
    """Return JSON-ready metadata per rejected observation, across all folders.

    Inputs must contain rejected crops only. Track IDs must describe individual
    targets, including for the experiment recipe whose gate uses whole events.
    This function does not alter any of its inputs or perform model learning.
    """
    _check_cancelled(is_cancelled)
    values = np.asarray(features, dtype=np.float32)
    count = len(observation_ids)
    if not count:
        return {}
    if values.ndim != 2 or len(values) != count or not np.isfinite(values).all():
        raise ValueError("rejection features must be finite [N, D]")
    if np.any(np.linalg.norm(values, axis=1) <= 1e-12):
        raise ValueError("rejection features must be nonzero")
    if any(len(x) != count for x in (cameras, tracks, contents)):
        raise ValueError("rejection metadata must align with features")
    if predicted_species is not None and len(predicted_species) != count:
        raise ValueError("predicted_species must align with features")
    sem_values = None
    if semantic_features is not None:
        sem_values = np.asarray(semantic_features, dtype=np.float32)
        if sem_values.ndim != 2 or len(sem_values) != count or not np.isfinite(sem_values).all():
            raise ValueError("semantic features must be finite [N, D_sem]")
        if np.any(np.linalg.norm(sem_values, axis=1) <= 1e-12):
            raise ValueError("semantic features must be nonzero")
    ids = list(map(str, observation_ids))
    if len(set(ids)) != count:
        raise ValueError("rejection observation IDs must be unique")
    # Stable order makes PCA, HDBSCAN tie resolution, run IDs and numbering
    # independent of folder selection / inference batch order.
    order = sorted(range(count), key=lambda i: ids[i])
    values = _unit(values[order])
    if sem_values is not None:
        sem_values = _unit(sem_values[order])
    preds = [_clean_pred(predicted_species[i]) for i in order] if predicted_species is not None else None
    ids = [ids[i] for i in order]
    cameras, tracks, contents = ([str(x[i]) for i in order] for x in (cameras, tracks, contents))
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    by_track, by_content = {}, {}
    for i in range(count):
        if i % 1024 == 0:
            _check_cancelled(is_cancelled)
        if tracks[i]:
            key = (cameras[i], tracks[i])
            merge(i, by_track.setdefault(key, i))
        if contents[i]:
            merge(i, by_content.setdefault(contents[i], i))
    units = defaultdict(list)
    for i in range(count):
        units[root(i)].append(i)
    members = list(units.values())
    representatives = []
    sem_reps = [] if sem_values is not None else None
    unit_preds = [] if preds is not None else None
    for rows in members:
        unique = {}
        unique_sem = {} if sem_values is not None else None
        for i in rows:
            ukey = contents[i] or ids[i]
            unique.setdefault(ukey, values[i])
            if unique_sem is not None:
                unique_sem.setdefault(ukey, sem_values[i])
        representatives.append(_unit(np.mean(list(unique.values()), axis=0)))
        if sem_reps is not None:
            sem_reps.append(_unit(np.mean(list(unique_sem.values()), axis=0)))
        if unit_preds is not None:
            known = [preds[i] for i in rows if preds[i]]
            unit_preds.append(Counter(known).most_common(1)[0][0] if known else "")
    representatives = np.asarray(representatives, dtype=np.float32)
    clustering_reps = representatives
    digest = hashlib.sha256()
    from sklearn import __version__ as sklearn_version
    is_partzoom = part_views is not None
    merge_sim = MERGE_SIMILARITY_PARTZOOM if is_partzoom else MERGE_SIMILARITY_1X
    knn_sim = NOISE_KNN_SIMILARITY_PARTZOOM if is_partzoom else NOISE_KNN_SIMILARITY_1X
    config = dict(version=ALGORITHM_VERSION, algorithm="sklearn.cluster.HDBSCAN",
                  implementation_version=sklearn_version,
                  min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES,
                  pca_dimensions=PCA_DIMENSIONS, cluster_selection_method="eom",
                  merge_method="complete", merge_similarity=merge_sim,
                  noise_knn_k=NOISE_KNN_K, noise_knn_similarity=knn_sim)
    if unit_preds is not None:
        config["semantic_split_threshold"] = SEMANTIC_DOMINANT_THRESHOLD
    if sem_reps is not None:
        sem_arr = np.asarray(sem_reps, dtype=np.float32)
        if len(members) >= 2:
            vis_c = _unit(representatives - representatives.mean(axis=0, keepdims=True))
            sem_c = _unit(sem_arr - sem_arr.mean(axis=0, keepdims=True))
        else:
            vis_c, sem_c = representatives, sem_arr
        clustering_reps = _unit(np.concatenate([vis_c, sem_c], axis=1)).astype(np.float32)
        config["semantic_fusion"] = "centered_50_50"
        digest.update(sem_arr.tobytes())
    pooled_views = None
    distances = None
    if part_views is not None:
        from .partzoom import pool_views, co_support
        x, vis, sharp = (np.asarray(v)[order] for v in part_views)
        # The sign is a night flag, not part of the sharpness magnitude.
        median = np.median(np.abs(sharp)) + 1e-6
        pooled = []
        for rows in members:
            unique = {}
            for i in rows:
                unique.setdefault(contents[i] or ids[i], i)
            idx = list(unique.values())
            pooled.append(pool_views(x[idx], vis[idx], sharp[idx], median))
        pooled_views, visibility = (np.stack(a) for a in zip(*pooled))
        config.update(version=2, distance="partzoom_co_support", pca_dimensions=None)
        digest.update(pooled_views.tobytes())
        digest.update(visibility.tobytes())
    if unit_preds is not None:
        digest.update(json.dumps(unit_preds, ensure_ascii=False).encode("utf-8"))
    digest.update(json.dumps([scope_id, model_fingerprint, config],
                             ensure_ascii=False, sort_keys=True).encode("utf-8"))
    for rows in members:
        digest.update(b"[")
        for i in rows:
            digest.update(json.dumps(ids[i], ensure_ascii=False).encode("utf-8"))
            digest.update(b",")
        digest.update(b"]")
    digest.update(memoryview(representatives))
    run_id = digest.hexdigest()
    labels = np.full(len(members), -1, dtype=int)
    strengths = np.zeros(len(members))
    _check_cancelled(is_cancelled)
    if len(members) > MIN_CLUSTER_SIZE:
        from sklearn.cluster import HDBSCAN
        from sklearn.decomposition import PCA
        from threadpoolctl import threadpool_limits

        projected = clustering_reps
        with threadpool_limits(limits=4):
            metric = "euclidean"
            if pooled_views is not None:
                # The precomputed HDBSCAN path also copies its square input.
                from system.host_memory import host_memory
                memory = host_memory()
                if memory and 24 * len(members)**2 > min(memory.available, memory.commit_available or memory.available):
                    raise MemoryError("Insufficient memory for the full Part-Zoom distance matrix")
                distances = np.empty((len(members),len(members)), dtype=np.float64)
                for begin in range(0,len(members),128):
                    _check_cancelled(is_cancelled)
                    # Computing both directions separately can give different
                    # float32 round-off across BLAS blocks. Mirror one triangle
                    # so sklearn sees an exactly symmetric distance matrix.
                    sl = slice(begin, begin + 128)
                    tail = slice(begin, None)
                    block = np.clip(1 - co_support(pooled_views[sl], visibility[sl],
                                                   pooled_views[tail], visibility[tail]), 0, 2)
                    square = block[:, :len(block)]
                    square[:] = (square + square.T) * .5
                    distances[sl, tail] = block
                    distances[tail, sl] = block.T
                np.fill_diagonal(distances,0)
                projected, metric = distances, "precomputed"
            elif min(projected.shape) > PCA_DIMENSIONS:
                projected = PCA(n_components=PCA_DIMENSIONS, svd_solver="randomized",
                                random_state=0, whiten=False).fit_transform(projected)
            _check_cancelled(is_cancelled)
            fitted = HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES,
                             metric=metric, cluster_selection_method="eom",
                             n_jobs=4, copy=True).fit(projected)
            labels, strengths = np.asarray(fitted.labels_, dtype=int).copy(), np.asarray(fitted.probabilities_, dtype=float).copy()
            # Step A: conservative same-species multi-cluster merge (CompleteLink)
            labels, strengths = _merge_clusters_complete(
                labels, strengths, clustering_reps=clustering_reps, distances=distances,
                unit_preds=unit_preds, merge_similarity=merge_sim, is_cancelled=is_cancelled,
            )
            # Step B: classifier-head semantic split guard (C4a_PredSplit)
            labels, strengths = _semantic_split_clusters(
                labels, strengths, unit_preds=unit_preds,
                min_cluster_size=MIN_CLUSTER_SIZE, dominant_threshold=SEMANTIC_DOMINANT_THRESHOLD,
            )
            # Step C: conservative kNN-5 noise absorption
            labels, strengths = _absorb_noise_knn(
                labels, strengths, clustering_reps=clustering_reps, distances=distances,
                unit_preds=unit_preds, tau_knn=knn_sim, is_cancelled=is_cancelled,
            )
    _check_cancelled(is_cancelled)
    # HDBSCAN numeric labels are local implementation details, not durable IDs.
    grouped = defaultdict(list)
    for j, label in enumerate(labels):
        if label >= 0:
            grouped[int(label)].append(j)
    clusters = sorted(grouped, key=lambda label: min(ids[i] for j in grouped[label] for i in members[j]))
    numbers = {label: index + 1 for index, label in enumerate(clusters)}
    sizes = {label: len(grouped[label]) for label in clusters}
    review_ranks = {}
    similarities = {}
    compactness = {}
    dom_meta = {}
    for label in clusters:
        indices = grouped[label]
        center = _unit(clustering_reps[indices].mean(axis=0))
        scores = np.clip(clustering_reps[indices] @ center, -1, 1)
        similarities.update(zip(indices, map(float, scores)))
        if len(indices) >= 2:
            if distances is not None:
                local_sim = 1.0 - distances[np.ix_(indices, indices)]
            else:
                local_sim = clustering_reps[indices] @ clustering_reps[indices].T
            iu = np.triu_indices(len(indices), k=1)
            compactness[label] = float(np.percentile(local_sim[iu], 25))
        else:
            compactness[label] = 1.0
        if unit_preds is not None:
            dom_sp, share, cnt = _cluster_pred_stats(indices, unit_preds)
            if cnt > 0:
                dom_meta[label] = (dom_sp, float(share))
    if distances is not None:
        for label in clusters:
            indices = np.asarray(grouped[label])
            local = distances[np.ix_(indices,indices)]
            selected = [int(local.sum(1).argmin())]
            while len(selected) < min(3,len(indices)):
                nearest = local[:,selected].min(axis=1)
                nearest[selected] = -1
                selected.append(int(nearest.argmax()))
            review_ranks.update({int(indices[k]):rank for rank,k in enumerate(selected,1)})
    output = {}
    for j, rows in enumerate(members):
        label = int(labels[j])
        noise = label < 0
        number = numbers.get(label, 0)
        pred_extra = {}
        if not noise and label in dom_meta:
            pred_extra = dict(dominant_prediction=dom_meta[label][0], prediction_agreement=dom_meta[label][1])
        for i in rows:
            output[ids[i]] = dict(
                cluster_id=f"{run_id}:{number}" if not noise else f"{run_id}:noise",
                candidate_number=number, model_fingerprint=str(model_fingerprint),
                event_count=sizes.get(label, 1), min_cluster_events=MIN_CLUSTER_SIZE,
                density_verified=not noise, is_noise=noise,
                status="noise" if noise else "clustered", run_id=run_id,
                membership_strength=float(strengths[j]), independent_target_count=len(members),
                **({"center_similarity": similarities[j], "internal_compactness": compactness[label]} if not noise else {}),
                **pred_extra,
                algorithm=config,
                **({"review_unit": ids[rows[0]], "representative_rank": review_ranks.get(j,0)}
                   if pooled_views is not None and not noise else {}),
            )
    return output


def failed_rejections(observation_ids, *, model_fingerprint, scope_id=""):
    """Persist an explicit failure without discarding successful classification."""
    run_id = hashlib.sha256(json.dumps([scope_id, str(model_fingerprint), sorted(observation_ids)]).encode()).hexdigest()
    return {oid: dict(cluster_id=f"{run_id}:failed", candidate_number=0,
                      model_fingerprint=str(model_fingerprint), event_count=0,
                      min_cluster_events=MIN_CLUSTER_SIZE, density_verified=False,
                      is_noise=False, status="failed", run_id=run_id)
            for oid in observation_ids}
