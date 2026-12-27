"""Transfer and sharpen coarse-mesh relief onto the back (-Z) of a refined mesh. The base surface is never smoothed."""
import numpy as np
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree

def load(path):
    m = trimesh.load(path, force='mesh')
    m.merge_vertices()
    return m

def samples(mesh, count):
    p, f = trimesh.sample.sample_surface(mesh, count, seed=0)
    return (np.asarray(p), np.asarray(mesh.face_normals[f]))

def align(src, src_n, base):
    scale = np.median(base.extents / np.ptp(src, axis=0))
    c_src, c_dst = ((src.min(0) + src.max(0)) / 2, base.bounds.mean(0))
    s, t = (scale, c_dst - c_src * scale)
    tree = cKDTree(samples(base, 200000)[0])
    pick = src[np.random.default_rng(0).choice(len(src), 20000, replace=False)]
    size = base.extents.max()
    for _ in range(25):
        moved = pick * s + t
        d, j = tree.query(moved, workers=-1)
        keep = d < max(np.percentile(d, 80), size * 0.002)
        a, b = (pick[keep], tree.data[j[keep]])
        a0, b0 = (a - a.mean(0), b - b.mean(0))
        s = (a0 * b0).sum() / (a0 ** 2).sum()
        t = b.mean(0) - s * a.mean(0)
    d = tree.query(pick * s + t, workers=-1)[0]
    return (src * s + t, float(np.median(d) / size), s, t)

def ramp(x, lo, hi):
    u = np.clip((x - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)

def spread(mesh, w, rounds):
    e = mesh.edges_unique
    n = len(mesh.vertices)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    for _ in range(rounds):
        w = 0.5 * w + 0.5 * (A @ w) / deg
    return w

def relief(A, deg, V, N, rounds):
    S = V
    for _ in range(rounds):
        S = A @ S / deg[:, None]
    return np.einsum('ij,ij->i', V - S, N)

def sharpen(base, merged, N, weight, amount, size):
    e = base.edges_unique
    n = len(base.vertices)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    V0, V1 = (np.asarray(base.vertices), np.asarray(merged.vertices))
    add = np.zeros(n)
    for rounds, gain in ((4, 1.0), (24, 0.5)):
        d0, d1 = (relief(A, deg, V0, N, rounds), relief(A, deg, V1, N, rounds))
        best = np.where(np.abs(d1) >= np.abs(d0), d1, d0)
        if rounds == 4:
            add += best - d1
        add += amount * gain * best
    add = np.clip(add, -size * 0.006, size * 0.003)
    return V1 + N * (add * weight)[:, None]

def despike(mesh, x, size):
    e = mesh.edges_unique
    n = len(x)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    for _ in range(12):
        near = A @ x / deg
        x = np.where(np.abs(x - near) > size * 0.0006, near, x)
    for _ in range(3):
        x = 0.5 * x + 0.5 * (A @ x) / deg
    return x

def merge(vec, d3d, strength=1.0, limit=0.008, sharpness=0.6):
    size = d3d.extents.max()
    src, src_n = samples(vec, 3000000)
    src, fit, _, _ = align(src, src_n, d3d)
    tree = cKDTree(src)
    V = np.asarray(d3d.vertices)
    N = np.asarray(d3d.vertex_normals)
    back = ramp(-N[:, 2], 0.05, 0.45)
    idx = np.nonzero(back > 0)[0]
    d, j = tree.query(V[idx], k=8, workers=-1, distance_upper_bound=size * limit * 2)
    found = np.isfinite(d)
    j = np.where(found, j, 0)
    q, qn = (src[j], src_n[j])
    agree = np.einsum('ikj,ij->ik', qn, N[idx])
    good = found & (agree > 0.7)
    num = np.einsum('ikj,ikj->ik', q - V[idx, None, :], qn)
    height = num / np.maximum(agree, 0.7)
    wk = np.where(good, 1 / (np.where(found, d, 1) + size * 0.0001) ** 2, 0)
    total = wk.sum(1)
    h = (wk * height).sum(1) / np.maximum(total, 1e-12)
    ok = (total > 0) & (np.abs(h) < size * limit)
    offset, valid = (np.zeros(len(V)), np.zeros(len(V)))
    offset[idx[ok]], valid[idx[ok]] = (h[ok], 1)
    offset = despike(d3d, offset, size)
    w = back * valid
    w = np.minimum(spread(d3d, w, 8), back) * valid
    out = d3d.copy()
    out.vertices = V + N * (offset * w * strength)[:, None]
    if sharpness > 0:
        out.vertices = sharpen(d3d, out, N, w, sharpness, size)
    return (out, dict(fit_error=fit, processed=int((w > 0.01).sum()), total=len(V), weight=w, offset=offset * w / size))
