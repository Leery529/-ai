"""Prozedurale "Night-City"-Strassenkarte: unregelmaessiges Gitter + Diagonalen/Highways.

Befahrbare Flaeche = Vereinigung von Kapseln um die Strassensegmente. Fuer schnelle
Abfragen (is_on_road, Lidar) wird die Flaeche auf ein Occupancy-Raster (Standard 0.5 m)
gerastert; dist_to_road_edge rechnet exakt ueber die Segmente.
"""
from __future__ import annotations

import heapq

import numpy as np

from cyberpath.spec import N_LIDAR, lidar_angles


class World:
    def __init__(self, seed: int | None = None, n_x: int = 8, n_y: int = 8,
                 block_min: float = 120.0, block_max: float = 250.0,
                 road_halfwidth: tuple[float, float] = (6.0, 10.0),
                 remove_frac: float = 0.12, n_diagonals: int = 6, resolution: float = 0.5):
        rng = np.random.default_rng(seed)
        self.seed = seed
        # --- Knoten: Gitter mit variablen Blockgroessen + Jitter
        xs = np.concatenate([[0.0], np.cumsum(rng.uniform(block_min, block_max, n_x - 1))])
        ys = np.concatenate([[0.0], np.cumsum(rng.uniform(block_min, block_max, n_y - 1))])
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        jitter = rng.uniform(-0.15, 0.15, (n_x, n_y, 2)) * block_min
        nodes = np.stack([gx, gy], axis=-1) + jitter
        self.nodes = nodes.reshape(-1, 2)
        nid = lambda i, j: i * n_y + j  # noqa: E731

        edges: dict[tuple[int, int], float] = {}  # (a,b) a<b -> Halbbreite
        def add(a, b, hw):
            edges[(min(a, b), max(a, b))] = hw
        for i in range(n_x):
            for j in range(n_y):
                if i + 1 < n_x:
                    add(nid(i, j), nid(i + 1, j), rng.uniform(*road_halfwidth))
                if j + 1 < n_y:
                    add(nid(i, j), nid(i, j + 1), rng.uniform(*road_halfwidth))
        # Highways: eine komplette Zeile und Spalte breiter
        hi, hj = rng.integers(1, n_x - 1), rng.integers(1, n_y - 1)
        for k in list(edges):
            a, b = k
            if (a // n_y == hi and b // n_y == hi) or (a % n_y == hj and b % n_y == hj):
                edges[k] = road_halfwidth[1] + 3.0
        # Diagonalen
        for _ in range(n_diagonals):
            i, j = rng.integers(0, n_x - 1), rng.integers(0, n_y - 1)
            if rng.random() < 0.5:
                add(nid(i, j), nid(i + 1, j + 1), rng.uniform(*road_halfwidth))
            else:
                add(nid(i + 1, j), nid(i, j + 1), rng.uniform(*road_halfwidth))
        # Kanten entfernen (Zusammenhang erhalten)
        keys = list(edges)
        rng.shuffle(keys)
        n_remove = int(remove_frac * len(keys))
        removed = 0
        for k in keys:
            if removed >= n_remove:
                break
            hw = edges.pop(k)
            if self._connected(len(self.nodes), edges):
                removed += 1
            else:
                edges[k] = hw

        self.edges = np.array(sorted(edges), dtype=np.int64)
        self.seg_hw = np.array([edges[tuple(e)] for e in self.edges], dtype=np.float64)
        self.seg_a = self.nodes[self.edges[:, 0]]
        self.seg_b = self.nodes[self.edges[:, 1]]
        self.adj: list[dict[int, float]] = [dict() for _ in range(len(self.nodes))]
        for a, b in self.edges:
            L = float(np.linalg.norm(self.nodes[a] - self.nodes[b]))
            self.adj[a][b] = L
            self.adj[b][a] = L
        self._rasterize(resolution)

    # ------------------------------------------------------------------ Graph
    @staticmethod
    def _connected(n, edges) -> bool:
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == n

    def dijkstra(self, start: int) -> np.ndarray:
        """Kuerzeste Distanzen von start zu allen Knoten."""
        dist = np.full(len(self.nodes), np.inf)
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, L in self.adj[u].items():
                nd = d + L
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def plan_route(self, start_node: int, goal_node: int) -> list[int]:
        """A* (euklidische Heuristik). Liefert Knoten-IDs inkl. Start und Ziel ([] falls unerreichbar)."""
        goal = self.nodes[goal_node]
        h = lambda n: float(np.hypot(*(self.nodes[n] - goal)))  # noqa: E731
        g = {start_node: 0.0}
        parent = {start_node: -1}
        pq = [(h(start_node), start_node)]
        closed = set()
        while pq:
            _, u = heapq.heappop(pq)
            if u in closed:
                continue
            if u == goal_node:
                path = [u]
                while parent[path[-1]] != -1:
                    path.append(parent[path[-1]])
                return path[::-1]
            closed.add(u)
            for v, L in self.adj[u].items():
                nd = g[u] + L
                if nd < g.get(v, np.inf):
                    g[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd + h(v), v))
        return []

    def route_length(self, route: list[int]) -> float:
        return float(sum(self.adj[a][b] for a, b in zip(route[:-1], route[1:])))

    def route_waypoints(self, route: list[int], spacing: float) -> np.ndarray:
        """Dichte Wegpunkte (M, 2) entlang der Route, Abstand ~spacing, letzter Punkt = Ziel."""
        poly = self.nodes[route]
        pts = [poly[0]]
        for p, q in zip(poly[:-1], poly[1:]):
            L = float(np.linalg.norm(q - p))
            n = max(1, int(np.ceil(L / spacing)))
            t = np.arange(1, n + 1)[:, None] / n
            pts.extend(p + t * (q - p))
        return np.asarray(pts, dtype=np.float64)

    # ------------------------------------------------------------ Geometrie
    def _rasterize(self, res: float):
        margin = 30.0
        lo = np.minimum(self.seg_a, self.seg_b).min(0) - margin
        hi = np.maximum(self.seg_a, self.seg_b).max(0) + margin
        self.res = res
        self.origin = lo
        shape = np.ceil((hi - lo) / res).astype(int) + 1
        grid = np.zeros(shape, dtype=bool)  # grid[ix, iy]
        for a, b, hw in zip(self.seg_a, self.seg_b, self.seg_hw):
            blo = np.floor((np.minimum(a, b) - hw - lo) / res).astype(int)
            bhi = np.ceil((np.maximum(a, b) + hw - lo) / res).astype(int) + 1
            cx = lo[0] + np.arange(blo[0], bhi[0]) * res
            cy = lo[1] + np.arange(blo[1], bhi[1]) * res
            px, py = np.meshgrid(cx, cy, indexing="ij")
            d = self._seg_dist(px, py, a, b)
            grid[blo[0]:bhi[0], blo[1]:bhi[1]] |= d <= hw
        self.grid = grid
        self.extent = (lo, hi)

    @staticmethod
    def _seg_dist(px, py, a, b):
        ab = b - a
        t = ((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9)
        t = np.clip(t, 0.0, 1.0)
        return np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))

    def is_on_road(self, pos) -> np.ndarray | bool:
        """Rasterabfrage; pos (2,) oder (N, 2)."""
        p = np.asarray(pos, dtype=np.float64)
        idx = np.rint((p - self.origin) / self.res).astype(np.int64)
        ix, iy = idx[..., 0], idx[..., 1]
        ok = (ix >= 0) & (iy >= 0) & (ix < self.grid.shape[0]) & (iy < self.grid.shape[1])
        out = np.zeros(ix.shape, dtype=bool)
        out[ok] = self.grid[ix[ok], iy[ok]]
        return bool(out) if out.ndim == 0 else out

    def dist_to_road_edge(self, pos) -> float:
        """Signierte Distanz zum Strassenrand (exakt): > 0 auf der Strasse, < 0 daneben."""
        p = np.asarray(pos, dtype=np.float64)
        ab = self.seg_b - self.seg_a
        t = np.clip(np.einsum("ij,ij->i", p - self.seg_a, ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
        d = np.linalg.norm(p - (self.seg_a + t[:, None] * ab), axis=1)
        return float(np.max(self.seg_hw - d))

    def lidar(self, pos, yaw: float, max_range: float, step: float | None = None) -> np.ndarray:
        """(N_LIDAR,) Distanz bis zum Strassenrand je Strahl (max_range = frei)."""
        step = step if step is not None else max(self.res, max_range / 100.0)
        r = np.arange(1, int(np.ceil(max_range / step)) + 1) * step  # (S,)
        ang = lidar_angles() + yaw
        dx, dy = np.cos(ang)[:, None] * r, np.sin(ang)[:, None] * r  # (N, S)
        ix = np.rint((pos[0] + dx - self.origin[0]) / self.res).astype(np.int64)
        iy = np.rint((pos[1] + dy - self.origin[1]) / self.res).astype(np.int64)
        np.clip(ix, 0, self.grid.shape[0] - 1, out=ix)
        np.clip(iy, 0, self.grid.shape[1] - 1, out=iy)
        free = self.grid[ix, iy]
        free[:, -1] = False  # Sentinel
        first = np.argmin(free, axis=1)
        out = np.where(first == len(r) - 1, max_range, r[first] - 0.5 * step)
        return np.minimum(out, max_range)
