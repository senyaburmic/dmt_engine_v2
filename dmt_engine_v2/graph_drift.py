import math
from typing import Dict, List, Tuple

Edge = Tuple[str, str, float]


def pearson_corr(z: List[List[float]], i: int, j: int) -> float:
    n = len(z)
    if n < 2:
        return 0.0
    mi = sum(z[t][i] for t in range(n)) / n
    mj = sum(z[t][j] for t in range(n)) / n
    num = sum((z[t][i] - mi) * (z[t][j] - mj) for t in range(n))
    di = math.sqrt(sum((z[t][i] - mi) ** 2 for t in range(n)))
    dj = math.sqrt(sum((z[t][j] - mj) ** 2 for t in range(n)))
    if di * dj < 1e-12:
        return 0.0
    return num / (di * dj)


def build_edges(cols: List[str], z: List[List[float]], threshold: float) -> List[Edge]:
    d = len(cols)
    edges: List[Edge] = []
    for i in range(d):
        for j in range(i + 1, d):
            r = pearson_corr(z, i, j)
            if abs(r) >= threshold:
                edges.append((cols[i], cols[j], round(r, 4)))
    edges.sort(key=lambda item: abs(item[2]), reverse=True)
    return edges


def node_centrality(cols: List[str], edges: List[Edge]) -> Dict[str, float]:
    scores = {c: 0.0 for c in cols}
    for a, b, r in edges:
        w = abs(r)
        scores[a] += w
        scores[b] += w
    return {k: round(v, 4) for k, v in sorted(scores.items(), key=lambda item: item[1], reverse=True)}


def drift_score(prev_edges: List[Edge], curr_edges: List[Edge]) -> float:
    prev_map: Dict[Tuple[str, str], float] = {(a, b): r for a, b, r in prev_edges}
    curr_map: Dict[Tuple[str, str], float] = {(a, b): r for a, b, r in curr_edges}
    keys = set(prev_map) | set(curr_map)
    if not keys:
        return 0.0
    diff = sum(abs(curr_map.get(k, 0.0) - prev_map.get(k, 0.0)) for k in keys)
    return round(diff / len(keys), 4)


def export_graphviz_dot(cols: List[str], edges: List[Edge]) -> str:
    lines = ["graph DMT_Topology {", "  rankdir=LR;", "  node [shape=box, style=rounded];"]
    for c in cols:
        lines.append(f'  "{c}";')
    for a, b, r in edges:
        color = "#c0392b" if r < 0 else "#2980b9"
        penwidth = round(1.0 + abs(r) * 3.0, 2)
        lines.append(f'  "{a}" -- "{b}" [label="{r}", color="{color}", penwidth={penwidth}];')
    lines.append("}")
    return "
".join(lines) + "
"
