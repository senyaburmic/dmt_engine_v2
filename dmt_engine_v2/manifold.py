import math
from typing import List, Tuple


def mean_std(matrix: List[List[float]]) -> Tuple[List[float], List[float]]:
    n = len(matrix)
    d = len(matrix[0])
    means = [sum(row[j] for row in matrix) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in matrix) / max(n - 1, 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds


def standardize(matrix: List[List[float]]) -> List[List[float]]:
    means, stds = mean_std(matrix)
    return [
        [(row[j] - means[j]) / stds[j] for j in range(len(row))]
        for row in matrix
    ]


def covariance_matrix(z: List[List[float]], ridge: float = 1e-4) -> List[List[float]]:
    n = len(z)
    d = len(z[0])
    denom = max(n - 1, 1)
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            val = sum(z[t][i] * z[t][j] for t in range(n)) / denom
            cov[i][j] = val
            cov[j][i] = val
        cov[i][i] += ridge
    return cov


def cholesky(matrix: List[List[float]]) -> List[List[float]]:
    d = len(matrix)
    low = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            s = sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                val = matrix[i][i] - s
                low[i][j] = math.sqrt(val if val > 1e-12 else 1e-12)
            else:
                low[i][j] = (matrix[i][j] - s) / low[j][j]
    return low


def solve_lower(low: List[List[float]], vec: List[float]) -> List[float]:
    d = len(vec)
    y = [0.0] * d
    for i in range(d):
        s = sum(low[i][k] * y[k] for k in range(i))
        y[i] = (vec[i] - s) / low[i][i]
    return y


def max_mahalanobis(z: List[List[float]], cov: List[List[float]]) -> float:
    low = cholesky(cov)
    best = 0.0
    for row in z:
        y = solve_lower(low, row)
        dist = math.sqrt(sum(v * v for v in y))
        if dist > best:
            best = dist
    return best


def top_eigenpairs(
    cov: List[List[float]],
    k: int,
    iters: int = 100,
) -> List[Tuple[float, List[float]]]:
    d = len(cov)
    work = [row[:] for row in cov]
    pairs: List[Tuple[float, List[float]]] = []

    for comp in range(min(k, d)):
        v = [1.0 / math.sqrt(d) + 0.013 * ((i + comp * 2) % 7) for i in range(d)]
        norm = math.sqrt(sum(x * x for x in v))
        v = [x / norm for x in v]

        eigenvalue = 0.0
        for _ in range(iters):
            wv = [sum(work[i][j] * v[j] for j in range(d)) for i in range(d)]
            eigenvalue = sum(v[i] * wv[i] for i in range(d))
            norm = math.sqrt(sum(x * x for x in wv))
            if norm < 1e-12:
                break
            v = [x / norm for x in wv]

        pairs.append((max(eigenvalue, 0.0), v))
        for i in range(d):
            for j in range(d):
                work[i][j] -= eigenvalue * v[i] * v[j]
    return pairs


def explained_variance_ratio(eigvals: List[float], trace: float) -> List[float]:
    denom = trace if trace > 1e-12 else 1.0
    return [round(val / denom, 4) for val in eigvals]
