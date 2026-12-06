"""Domain 2: workflow / architecture DAGs rendered with networkx + matplotlib Agg."""

from __future__ import annotations

from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from ..schema import AnswerType, DomainType, PerturbationType  # noqa: E402
from .base import BaseTaskGenerator, GroupSpec, derive_seed, format_number  # noqa: E402
from .charts import _figure_to_image  # noqa: E402

NODE_POOL = ("Auth", "API", "Cache", "Queue", "DB", "Worker", "Billing", "Audit",
             "Search", "Gateway", "Notify", "Storage")
QUESTION_KINDS = ("shortest_path", "max_out_degree", "max_in_degree", "reachability")
NODE_SIZE = 2400
DPI = 100
DECOY_WORDS = ("legacy", "v2", "deprecated", "beta", "sunset", "shadow")


def build_graph(metadata: dict[str, Any]) -> nx.DiGraph:
    g = nx.DiGraph()
    for node in metadata["nodes"]:
        g.add_node(node, layer=int(metadata["layers"][node]))
    for u, v, w in metadata["edges"]:
        g.add_edge(u, v, weight=int(w))
    return g


class GraphTaskGenerator(BaseTaskGenerator):
    domain = DomainType.GRAPH

    # ------------------------------------------------------------------ spec
    def build_spec(self, rng: np.random.Generator, seed: int) -> GroupSpec:
        for _ in range(200):
            spec = self._try_build(rng)
            if spec is not None:
                return spec
        raise RuntimeError(f"Could not build a valid DAG task for seed {seed}")

    def _try_build(self, rng: np.random.Generator) -> Optional[GroupSpec]:
        n = int(rng.integers(5, 10))
        names = [NODE_POOL[i] for i in rng.choice(len(NODE_POOL), size=n, replace=False)]
        n_layers = int(rng.integers(3, 5)) if n >= 6 else 3
        sizes = [1] * n_layers
        for _ in range(n - n_layers):
            open_layers = [i for i, s in enumerate(sizes) if s < 3]
            sizes[open_layers[int(rng.integers(len(open_layers)))]] += 1
        it = iter(names)
        layer_nodes = [[next(it) for _ in range(s)] for s in sizes]

        edges: dict[tuple[str, str], int] = {}
        for li in range(1, n_layers):
            prev, cur = layer_nodes[li - 1], layer_nodes[li]
            for v in cur:
                m = int(rng.integers(1, min(2, len(prev)) + 1))
                for u in rng.choice(prev, size=m, replace=False):
                    edges[(str(u), v)] = int(rng.integers(1, 10))
            for u in prev:
                if not any(e[0] == u for e in edges):
                    v = cur[int(rng.integers(len(cur)))]
                    edges[(u, v)] = int(rng.integers(1, 10))

        # Barycenter ordering within each layer reduces edge crossings.
        for li in range(1, n_layers):
            prev_index = {u: i for i, u in enumerate(layer_nodes[li - 1])}

            def bary(v: str, _pi: dict[str, int] = prev_index) -> tuple[float, str]:
                parents = [_pi[u] for (u, w) in edges if w == v and u in _pi]
                return (float(np.mean(parents)) if parents else 0.0, v)

            layer_nodes[li] = sorted(layer_nodes[li], key=bary)

        layers = {node: li for li, nodes in enumerate(layer_nodes) for node in nodes}
        ordered = [node for nodes in layer_nodes for node in nodes]
        edge_list = [[u, v, w] for (u, v), w in sorted(edges.items(), key=lambda e: (layers[e[0][0]], e[0]))]
        metadata: dict[str, Any] = {"nodes": ordered, "layers": layers, "edges": edge_list}
        g = build_graph(metadata)

        kind = QUESTION_KINDS[int(rng.integers(len(QUESTION_KINDS)))]
        if kind == "shortest_path":
            pairs = [(s, t) for s in ordered for t in ordered
                     if layers[t] - layers[s] >= 2 and nx.has_path(g, s, t)]
            if not pairs:
                return None
            multi = [p for p in pairs if sum(1 for _ in nx.all_simple_paths(g, p[0], p[1])) >= 2]
            pool = multi if multi and rng.random() < 0.7 else pairs
            s, t = pool[int(rng.integers(len(pool)))]
            cost = nx.shortest_path_length(g, s, t, weight="weight")
            path = nx.shortest_path(g, s, t, weight="weight")
            metadata.update(question_kind=kind, params={"source": s, "target": t}, answer_path=path)
            return GroupSpec(
                sub_type="shortest_path", difficulty="hard" if (s, t) in multi else "medium",
                question=(f"Following the arrow directions, what is the minimum total edge weight "
                          f"of a path from {s} to {t}?"),
                ground_truth=format_number(cost), answer_type=AnswerType.NUMBER,
                metadata=metadata, tolerance=0.0,
            )
        if kind in ("max_out_degree", "max_in_degree"):
            deg = dict(g.out_degree()) if kind == "max_out_degree" else dict(g.in_degree())
            top = max(deg.values())
            winners = [k for k, d in deg.items() if d == top]
            if len(winners) != 1:
                return None
            metadata.update(question_kind=kind, params={})
            direction = "outgoing" if kind == "max_out_degree" else "incoming"
            return GroupSpec(
                sub_type=kind, difficulty="easy",
                question=f"Which node has the most {direction} arrows ({direction} edges)?",
                ground_truth=winners[0], answer_type=AnswerType.STRING, metadata=metadata,
            )
        want = bool(rng.random() < 0.5)
        pairs = [(s, t) for s in ordered for t in ordered
                 if layers[s] < layers[t] and nx.has_path(g, s, t) == want]
        if not pairs:
            return None
        s, t = pairs[int(rng.integers(len(pairs)))]
        metadata.update(question_kind="reachability", params={"source": s, "target": t})
        return GroupSpec(
            sub_type="reachability", difficulty="medium",
            question=(f"Following the arrow directions, is there a directed path from {s} to {t}? "
                      f"Answer Yes or No."),
            ground_truth="Yes" if want else "No", answer_type=AnswerType.BOOLEAN, metadata=metadata,
        )

    # ---------------------------------------------------------------- render
    def render(self, spec: GroupSpec, perturbation: PerturbationType, seed: int) -> Image.Image:
        md = spec.metadata
        rng = np.random.default_rng(derive_seed(seed, "graph-render", perturbation.value))
        clutter = perturbation == PerturbationType.VISUAL_CLUTTER
        g = build_graph(md)
        # Explicit ordered layer lists: passing subset_key="layer" makes networkx group nodes
        # into sets, whose order depends on PYTHONHASHSEED and breaks cross-process determinism.
        layer_lists: dict[int, list[str]] = {}
        for node in md["nodes"]:
            layer_lists.setdefault(int(g.nodes[node]["layer"]), []).append(node)
        pos = nx.multipartite_layout(g, subset_key=dict(sorted(layer_lists.items())),
                                     align="vertical", scale=1.0)
        pos = {k: (float(v[0]), float(v[1])) for k, v in pos.items()}

        fig = Figure(figsize=(10, 6), dpi=DPI, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.03, 0.08, 0.94, 0.82))
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        ax.set_xlim(min(xs) - 0.22, max(xs) + 0.22)
        ax.set_ylim(min(ys) - 0.32, max(ys) + 0.32)

        to_px = ax.transData.transform
        node_px = {k: to_px(p) for k, p in pos.items()}
        node_radius_px = (NODE_SIZE ** 0.5) / 2 * DPI / 72

        if clutter:
            ax.set_facecolor("#eef1f6")
            ax.set_axis_on()
            ax.set_xticks(np.linspace(*ax.get_xlim(), 21))
            ax.set_yticks(np.linspace(*ax.get_ylim(), 13))
            ax.grid(True, color="#c7ced9", lw=0.8)
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            placed = 0
            for _ in range(60):
                if placed >= 5:
                    break
                px, py = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
                p_px = to_px((px, py))
                if min(np.hypot(*(p_px - c)) for c in node_px.values()) < 2.6 * node_radius_px:
                    continue
                ax.scatter([px], [py], s=NODE_SIZE, facecolors="none", edgecolors="#64748b",
                           linestyle="--", linewidths=1.2, alpha=0.25, zorder=1)
                ax.text(px, py, DECOY_WORDS[placed % len(DECOY_WORDS)], fontsize=11, color="#64748b",
                        alpha=0.3, ha="center", va="center", rotation=float(rng.uniform(-25, 25)), zorder=1)
                placed += 1
        else:
            ax.set_axis_off()

        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=NODE_SIZE,
                               node_color="#e0e7ff" if clutter else "#dbeafe",
                               edgecolors="#1e3a8a", linewidths=2)
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=9, font_weight="bold", font_color="#0f172a")

        rads = {(u, v): (float(rng.uniform(0.12, 0.32) * (1 if rng.random() < 0.5 else -1)) if clutter else 0.0)
                for u, v in g.edges()}
        curves = {e: self._bezier(node_px[e[0]], node_px[e[1]], r) for e, r in rads.items()}
        inv = ax.transData.inverted()
        placed_labels: list[np.ndarray] = []
        for u, v, data in g.edges(data=True):
            style = f"arc3,rad={rads[(u, v)]:.3f}"
            others = [c for e, c in curves.items() if e != (u, v)]
            label_px = self._choose_label_point(curves[(u, v)], node_px, placed_labels, node_radius_px, others)
            nx.draw_networkx_edges(g, pos, edgelist=[(u, v)], ax=ax, arrows=True, arrowstyle="-|>",
                                   arrowsize=20, width=1.8, node_size=NODE_SIZE,
                                   edge_color="#475569" if clutter else "#334155", connectionstyle=style)
            lx, ly = inv.transform(label_px)
            ax.text(lx, ly, str(data["weight"]), fontsize=11, fontweight="bold", color="#b91c1c",
                    ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#94a3b8", lw=0.8))

        ax.set_xlim(min(xs) - 0.22, max(xs) + 0.22)
        ax.set_ylim(min(ys) - 0.32, max(ys) + 0.32)
        fig.text(0.03, 0.95, "Service Dependency Graph", fontsize=14, fontweight="bold", ha="left")
        fig.text(0.03, 0.03, "Arrows point from caller to callee. Red numbers are edge weights (call cost).",
                 fontsize=10, ha="left", color="#334155")
        return _figure_to_image(fig)

    @staticmethod
    def _bezier(src: np.ndarray, dst: np.ndarray, rad: float, n: int = 41) -> np.ndarray:
        """Sample matplotlib's arc3 quadratic Bezier (display coords), as used by FancyArrowPatch."""
        mid = (src + dst) / 2.0
        d = dst - src
        ctrl = np.array([mid[0] + rad * d[1], mid[1] - rad * d[0]])
        t = np.linspace(0.0, 1.0, n)[:, None]
        return (1 - t) ** 2 * src + 2 * t * (1 - t) * ctrl + t ** 2 * dst

    @staticmethod
    def _poly_dist(p: np.ndarray, poly: np.ndarray) -> float:
        a, b = poly[:-1], poly[1:]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9), 0, 1)
        proj = a + t[:, None] * ab
        return float(np.min(np.hypot(*(p - proj).T)))

    @classmethod
    def _choose_label_point(cls, curve: np.ndarray, node_px: dict[str, np.ndarray], placed: list[np.ndarray],
                            node_radius_px: float, other_curves: list[np.ndarray]) -> np.ndarray:
        """Greedy label position along the edge's own curve that keeps clear of other labels, nodes
        and every other edge, so each weight is unambiguously attributable to one edge."""
        n = len(curve) - 1
        best, best_score = curve[n // 2], -1.0
        for frac in (0.5, 0.42, 0.58, 0.35, 0.65, 0.28, 0.72, 0.22, 0.78):
            p = curve[int(round(frac * n))]
            d_labels = min((float(np.hypot(*(p - q))) for q in placed), default=1e9)
            d_nodes = min(float(np.hypot(*(p - c))) for c in node_px.values()) - node_radius_px
            d_edges = min((cls._poly_dist(p, c) for c in other_curves), default=1e9)
            score = min(d_labels / 32.0, d_nodes / 14.0, d_edges / 22.0)
            if score >= 1.0:
                best = p
                break
            if score > best_score:
                best, best_score = p, score
        placed.append(best)
        return best
