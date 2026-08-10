import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression


def normalize(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def run_scope(X, cell_types=None, truth_mask=None, config=None):
    config = config or {}
    N, G = X.shape

    libsize = X.sum(axis=1, keepdims=True)
    X_norm = np.log1p(X / (libsize + 1e-8) * 1e4)

    dim = min(int(config.get("struct_pca_dim", 30)), max(1, min(X_norm.shape) - 1))
    H = PCA(n_components=dim).fit_transform(X_norm)

    # query k+1 neighbors then drop self-neighbor to avoid optimistic local statistics
    k = max(1, int(config.get("struct_knn_k", 30)))
    query_k = min(N, k + 1)
    nn = NearestNeighbors(n_neighbors=query_k).fit(H)
    dists, idx = nn.kneighbors(H)
    if query_k > 1:
        dists = dists[:, 1:]
        idx = idx[:, 1:]
    else:
        dists = dists[:, :1]
        idx = idx[:, :1]

    tau = np.median(dists)
    W = np.exp(-dists**2 / (tau**2 + 1e-8))
    W = W / (W.sum(axis=1, keepdims=True) + 1e-8)

    gene_detect = (X > 0).mean(axis=0)
    gene_mean = np.log1p(X).mean(axis=0)
    depth = np.log1p(libsize[:, 0])

    feats = []
    labels = []
    index_map = []

    for i in range(N):
        neigh = idx[i]
        w = W[i]
        Xn = X[neigh]

        support = ((Xn > 0) * w[:, None]).sum(0)
        expr = np.log1p((Xn * w[:, None]).sum(0))
        disp = np.var(np.log1p(Xn + 1e-8), axis=0)

        zero_idx = np.where(X[i] == 0)[0]
        if len(zero_idx) == 0:
            continue

        F = np.stack([
            normalize(support[zero_idx]),
            normalize(expr[zero_idx]),
            normalize(gene_detect[zero_idx]),
            normalize(gene_mean[zero_idx]),
            normalize(np.full_like(zero_idx, depth[i])),
            normalize(disp[zero_idx])
        ], axis=1)

        feats.append(F)
        index_map.append((i, zero_idx))

        if truth_mask is not None:
            labels.append(truth_mask[i, zero_idx])

    feats = np.concatenate(feats, axis=0)

    # IMPORTANT: using truth_mask directly here would leak labels into stage1 selection.
    # Keep it disabled by default; only allow it when the caller explicitly opts in.
    allow_truth_supervision = bool(config.get("allow_truth_supervision", False))
    if truth_mask is not None and allow_truth_supervision:
        labels = np.concatenate(labels, axis=0)
        unique = np.unique(labels)
        if unique.size >= 2:
            clf = LogisticRegression(max_iter=200, class_weight="balanced")
            clf.fit(feats, labels)
            prob = clf.predict_proba(feats)[:, 1]
        else:
            w = np.array([0.5, 0.2, 0.1, 0.1, 0.1, -0.2], dtype=np.float32)
            prob = 1 / (1 + np.exp(-(feats @ w)))
    else:
        w = np.array([0.5, 0.2, 0.1, 0.1, 0.1, -0.2], dtype=np.float32)
        prob = 1 / (1 + np.exp(-(feats @ w)))

    dense = np.zeros_like(X, dtype=np.float32)

    ptr = 0
    for i, zero_idx in index_map:
        n = len(zero_idx)
        dense[i, zero_idx] = prob[ptr:ptr+n]
        ptr += n

    thr = config.get("threshold", 0.1)
    mask = (dense > thr).astype(np.uint8)

    return dense, mask