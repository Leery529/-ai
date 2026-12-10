"""Routing in the real game without access to its navmesh / road network.

(a) RoadGraphBuilder: road graph learned from recorded driving traces (grid cells).
(b) straight_line_route: fallback when no graph is available.
(c) RouteTracker: progress along a waypoint polyline.
"""
from __future__ import annotations

import heapq
import json
import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]


def resample_polyline(points, spacing: float) -> np.ndarray:
    """Resample a polyline so consecutive points are ``spacing`` m apart (last point kept)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    out = [pts[0]]
    carry = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        L = float(np.hypot(*seg))
        if L < 1e-9:
            continue
        s = spacing - carry
        while s <= L + 1e-9:
            out.append(a + seg * (s / L))
            s += spacing
        carry = L - (s - spacing)
    if np.hypot(*(out[-1] - pts[-1])) > 1e-6:
        out.append(pts[-1])
    return np.asarray(out)


def straight_line_route(pos, goal, spacing: float) -> np.ndarray:
    """Fallback: straight line from pos to goal, waypoints every ``spacing`` m (pos excluded)."""
    wps = resample_polyline([pos, goal], spacing)
    return wps[1:] if len(wps) > 1 else np.asarray(goal, dtype=np.float64).reshape(1, 2)


class RoadGraphBuilder:
    """Grid-snapped road graph from driving traces.

    Each position is snapped to a ``cell`` m grid; consecutive distinct cells
    get an (undirected by default) edge. Node position = mean of all samples
    in the cell (so the graph follows the actual driven line).
    """

    def __init__(self, cell: float = 10.0, directed: bool = False):
        self.cell = float(cell)
        self.directed = directed
        self.sum: Dict[Cell, np.ndarray] = {}
        self.count: Dict[Cell, int] = {}
        self.edges: Dict[Cell, set] = {}

    def _snap(self, p) -> Cell:
        return (int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))

    def add_trace(self, positions: Iterable, max_jump: float = 50.0) -> None:
        prev: Optional[Cell] = None
        prev_p = None
        for p in np.asarray(list(positions), dtype=np.float64).reshape(-1, 2):
            c = self._snap(p)
            self.sum[c] = self.sum.get(c, np.zeros(2)) + p
            self.count[c] = self.count.get(c, 0) + 1
            self.edges.setdefault(c, set())
            # teleports / loading screens break the trace
            if prev is not None and c != prev and np.hypot(*(p - prev_p)) <= max_jump:
                self.edges[prev].add(c)
                if not self.directed:
                    self.edges[c].add(prev)
            prev, prev_p = c, p

    # --- nodes ------------------------------------------------------------
    def node_pos(self, c: Cell) -> np.ndarray:
        return self.sum[c] / self.count[c]

    @property
    def nodes(self) -> List[Cell]:
        return list(self.sum.keys())

    def nearest_node(self, p) -> Optional[Cell]:
        if not self.sum:
            return None
        keys = self.nodes
        P = np.array([self.node_pos(k) for k in keys])
        i = int(np.argmin(np.hypot(P[:, 0] - p[0], P[:, 1] - p[1])))
        return keys[i]

    # --- search -----------------------------------------------------------
    def astar(self, start: Cell, goal: Cell) -> Optional[List[Cell]]:
        if start not in self.sum or goal not in self.sum:
            return None
        gpos = self.node_pos(goal)
        h = lambda c: float(np.hypot(*(self.node_pos(c) - gpos)))
        openq = [(h(start), 0.0, start)]
        g = {start: 0.0}
        parent: Dict[Cell, Cell] = {}
        closed = set()
        while openq:
            _, gc, c = heapq.heappop(openq)
            if c in closed:
                continue
            if c == goal:
                path = [c]
                while c in parent:
                    c = parent[c]
                    path.append(c)
                return path[::-1]
            closed.add(c)
            cp = self.node_pos(c)
            for n in self.edges.get(c, ()):
                ng = gc + float(np.hypot(*(self.node_pos(n) - cp)))
                if ng < g.get(n, float("inf")):
                    g[n] = ng
                    parent[n] = c
                    heapq.heappush(openq, (ng + h(n), ng, n))
        return None

    def route(self, pos, goal, spacing: float) -> Optional[np.ndarray]:
        """Waypoints from pos to goal along the graph (ends exactly at goal), or None."""
        s, t = self.nearest_node(pos), self.nearest_node(goal)
        if s is None or t is None:
            return None
        path = self.astar(s, t)
        if path is None:
            return None
        pts = [np.asarray(pos, dtype=np.float64)] + [self.node_pos(c) for c in path] + [np.asarray(goal, dtype=np.float64)]
        wps = resample_polyline(pts, spacing)
        return wps[1:] if len(wps) > 1 else wps

    # --- io ---------------------------------------------------------------
    def to_dict(self) -> dict:
        keys = self.nodes
        idx = {k: i for i, k in enumerate(keys)}
        return {
            "cell": self.cell,
            "directed": self.directed,
            "nodes": [[k[0], k[1], float(self.sum[k][0]), float(self.sum[k][1]), int(self.count[k])] for k in keys],
            "edges": [[idx[a], idx[b]] for a in keys for b in self.edges.get(a, ())],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RoadGraphBuilder":
        g = cls(cell=d["cell"], directed=d.get("directed", False))
        keys = []
        for cx, cy, sx, sy, n in d["nodes"]:
            k = (int(cx), int(cy))
            keys.append(k)
            g.sum[k] = np.array([sx, sy], dtype=np.float64)
            g.count[k] = int(n)
            g.edges.setdefault(k, set())
        for a, b in d["edges"]:
            g.edges[keys[a]].add(keys[b])
        return g

    def save(self, path) -> None:
        path = str(path)
        d = self.to_dict()
        if path.endswith(".npz"):
            np.savez_compressed(path, cell=d["cell"], directed=d["directed"],
                                nodes=np.asarray(d["nodes"], dtype=np.float64).reshape(-1, 5),
                                edges=np.asarray(d["edges"], dtype=np.int64).reshape(-1, 2))
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(d, f)

    @classmethod
    def load(cls, path) -> "RoadGraphBuilder":
        path = str(path)
        if path.endswith(".npz"):
            z = np.load(path)
            return cls.from_dict({"cell": float(z["cell"]), "directed": bool(z["directed"]),
                                  "nodes": z["nodes"].tolist(), "edges": z["edges"].tolist()})
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class RouteTracker:
    """Tracks progress along a waypoint list.

    ``update(pos)`` advances the current index (a waypoint counts as passed when
    within ``reach`` m or when the agent is past it along the segment) and
    returns the remaining route length. ``needs_replan`` is set when the agent
    is more than ``max_off_route`` m away from the route polyline.
    """

    def __init__(self, waypoints, reach: float = 8.0, max_off_route: float = 40.0):
        self.wps = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        if len(self.wps) == 0:
            raise ValueError("empty route")
        self.reach = reach
        self.max_off_route = max_off_route
        self.idx = 0
        self.off_route = 0.0
        self.needs_replan = False
        self._seg = np.hypot(*np.diff(self.wps, axis=0).T) if len(self.wps) > 1 else np.zeros(0)
        # tail[i] = route length from wps[i] to the end
        self._tail = np.concatenate([np.cumsum(self._seg[::-1])[::-1], [0.0]]) if len(self.wps) > 1 else np.zeros(1)

    @property
    def goal(self) -> np.ndarray:
        return self.wps[-1]

    def _advance(self, pos) -> None:
        n = len(self.wps)
        while self.idx < n - 1:
            w = self.wps[self.idx]
            if np.hypot(*(pos - w)) < self.reach:
                self.idx += 1
                continue
            nxt = self.wps[self.idx + 1]
            seg = nxt - w
            if float(np.dot(pos - w, seg)) > 0.0:
                self.idx += 1  # already past this waypoint
                continue
            break

    def update(self, pos) -> float:
        pos = np.asarray(pos, dtype=np.float64).reshape(2)
        self._advance(pos)
        self.off_route = self._dist_to_route(pos)
        self.needs_replan = self.off_route > self.max_off_route
        return self.remaining(pos)

    def _dist_to_route(self, pos) -> float:
        lo = max(self.idx - 1, 0)
        pts = self.wps[lo:]
        if len(pts) == 1:
            return float(np.hypot(*(pos - pts[0])))
        best = float("inf")
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            L2 = float(np.dot(ab, ab))
            u = 0.0 if L2 < 1e-12 else float(np.clip(np.dot(pos - a, ab) / L2, 0.0, 1.0))
            best = min(best, float(np.hypot(*(pos - (a + u * ab)))))
        return best

    def remaining(self, pos) -> float:
        pos = np.asarray(pos, dtype=np.float64).reshape(2)
        return float(np.hypot(*(self.wps[self.idx] - pos)) + self._tail[self.idx])

    def next_waypoints(self, n: int) -> np.ndarray:
        return self.wps[self.idx:self.idx + n]

    def at_goal(self, pos, radius: float) -> bool:
        return float(np.hypot(*(np.asarray(pos) - self.goal))) < radius
