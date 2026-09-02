"""Expiration-aware incremental connectivity for the private core-cell graph.

The privacy mechanism supplies an already-private active-cell set.  This module
never accesses raw points or counts.  It maintains a spanning forest plus all
active non-tree grid edges, repairs only components affected by deleted cells,
and returns exactly the same connected-component partition as a full rebuild.

The implementation is correctness-first Python.  Its interface deliberately
matches a future Euler-tour-tree backend: updates are expressed as inserted and
deleted vertices, replacement work is counted explicitly, and a hybrid caller
may rebuild when a change is too large for incremental repair to be worthwhile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

Cell = int
Edge = Tuple[Cell, Cell]


def _edge(u: Cell, v: Cell) -> Edge:
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class ForestUpdate:
    """Diagnostics for one incremental update."""

    added_vertices: int
    removed_vertices: int
    tree_links: int
    tree_cuts: int
    replacement_links: int
    replacement_probes: int
    forest_churn: int
    active_vertices: int
    tree_edges: int
    non_tree_edges: int
    mode: str = "dynamic"


class ExpirationAwareDynamicForest:
    """Maintain exact connectivity of a graph induced by active grid cells.

    ``neighbors`` is fixed public geometry.  An edge exists exactly when both
    endpoints are active and each appears in the other's public neighbor list.
    Expiration scores affect only which valid tree edge is selected; therefore
    inaccurate scores can change forest shape and later work, but never the
    connected-component partition.
    """

    def __init__(self, neighbors: Sequence[Sequence[Cell]]):
        self.neighbors: Tuple[Tuple[Cell, ...], ...] = tuple(
            tuple(sorted(set(local))) for local in neighbors
        )
        self.active: Set[Cell] = set()
        self.tree_adj: List[Set[Cell]] = [set() for _ in self.neighbors]
        self.non_tree_adj: List[Set[Cell]] = [set() for _ in self.neighbors]
        self.tree_edges: Set[Edge] = set()
        self.non_tree_edges: Set[Edge] = set()
        self.component_of: Dict[Cell, int] = {}
        self.component_members: Dict[int, Set[Cell]] = {}
        self._next_component_id = 0

    def _new_component(self, members: Iterable[Cell]) -> int:
        component = set(members)
        component_id = self._next_component_id
        self._next_component_id += 1
        self.component_members[component_id] = component
        for cell in component:
            self.component_of[cell] = component_id
        return component_id

    def _merge_component_ids(self, first: int, second: int) -> int:
        if first == second:
            return first
        left = self.component_members[first]
        right = self.component_members[second]
        if len(left) < len(right):
            first, second = second, first
            left, right = right, left
        left.update(right)
        for cell in right:
            self.component_of[cell] = first
        del self.component_members[second]
        return first

    def _add_tree_edge(self, u: Cell, v: Cell) -> None:
        edge = _edge(u, v)
        if edge in self.non_tree_edges:
            self.non_tree_edges.remove(edge)
            self.non_tree_adj[u].discard(v)
            self.non_tree_adj[v].discard(u)
        if edge not in self.tree_edges:
            self.tree_edges.add(edge)
            self.tree_adj[u].add(v)
            self.tree_adj[v].add(u)

    def _remove_tree_edge(self, u: Cell, v: Cell) -> None:
        edge = _edge(u, v)
        if edge in self.tree_edges:
            self.tree_edges.remove(edge)
            self.tree_adj[u].discard(v)
            self.tree_adj[v].discard(u)

    def _add_non_tree_edge(self, u: Cell, v: Cell) -> None:
        edge = _edge(u, v)
        if edge in self.tree_edges or edge in self.non_tree_edges:
            return
        self.non_tree_edges.add(edge)
        self.non_tree_adj[u].add(v)
        self.non_tree_adj[v].add(u)

    def _remove_non_tree_edge(self, u: Cell, v: Cell) -> None:
        edge = _edge(u, v)
        if edge in self.non_tree_edges:
            self.non_tree_edges.remove(edge)
            self.non_tree_adj[u].discard(v)
            self.non_tree_adj[v].discard(u)

    def _forest_components(self, subset: Set[Cell]) -> List[Set[Cell]]:
        remaining = set(subset)
        components: List[Set[Cell]] = []
        # One sorted pass preserves the previous minimum-root order without
        # repeatedly scanning the remaining set for every isolated fragment.
        for start in sorted(subset):
            if start not in remaining:
                continue
            remaining.remove(start)
            component = {start}
            stack = [start]
            while stack:
                cell = stack.pop()
                for other in self.tree_adj[cell]:
                    if other in remaining:
                        remaining.remove(other)
                        component.add(other)
                        stack.append(other)
            components.append(component)
        return components

    @staticmethod
    def _edge_horizon(edge: Edge, expiration: Mapping[Cell, int]) -> Tuple[int, int, int]:
        u, v = edge
        return min(expiration.get(u, 0), expiration.get(v, 0)), -u, -v

    def _repair(
        self,
        affected: Set[Cell],
        expiration: Mapping[Cell, int],
    ) -> Tuple[int, int]:
        """Reconnect exactly the graph-connected fragments in ``affected``.

        Search is small-fragment-first.  A full public-neighbor scan is used,
        so declaring a split is sound even when the replacement is not already
        present in a cached non-tree bucket.
        """

        fragments = self._forest_components(affected)
        if len(fragments) <= 1:
            return 0, 0
        fragment_of = {
            cell: index for index, fragment in enumerate(fragments) for cell in fragment
        }

        # Every active graph edge is stored as either a tree or non-tree edge.
        # Once the deleted tree edges are removed, every surviving edge between
        # two forest fragments is therefore present in ``non_tree_adj``.  Scan
        # that exact index once, instead of repeatedly rescanning public grid
        # neighborhoods after every successful replacement.
        candidates: Set[Edge] = set()
        probes = 0
        for fragment in sorted(fragments, key=lambda part: (len(part), min(part))):
            for u in fragment:
                for v in self.non_tree_adj[u]:
                    if u >= v or v not in affected:
                        continue
                    probes += 1
                    if fragment_of[u] != fragment_of[v]:
                        candidates.add((u, v))

        parent = list(range(len(fragments)))
        size = [len(fragment) for fragment in fragments]

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> bool:
            first = find(first)
            second = find(second)
            if first == second:
                return False
            if size[first] < size[second]:
                first, second = second, first
            parent[second] = first
            size[first] += size[second]
            return True

        replacement_links = 0
        # A maximum-horizon spanning forest of the fragment graph preserves
        # exact current connectivity while preferring longer-lived repairs.
        for u, v in sorted(
            candidates,
            key=lambda edge: self._edge_horizon(edge, expiration),
            reverse=True,
        ):
            if union(fragment_of[u], fragment_of[v]):
                self._add_tree_edge(u, v)
                replacement_links += 1
        return replacement_links, probes

    def _delete_vertex(
        self,
        cell: Cell,
        expiration: Mapping[Cell, int],
    ) -> Tuple[int, int, int]:
        old_component_id = self.component_of[cell]
        old_members = set(self.component_members.pop(old_component_id))
        for member in old_members:
            self.component_of.pop(member, None)

        tree_neighbors = list(self.tree_adj[cell])
        non_tree_neighbors = list(self.non_tree_adj[cell])
        for other in tree_neighbors:
            self._remove_tree_edge(cell, other)
        for other in non_tree_neighbors:
            self._remove_non_tree_edge(cell, other)
        self.active.remove(cell)

        remaining = old_members - {cell}
        replacement_links, probes = self._repair(remaining, expiration)
        for component in self._forest_components(remaining):
            self._new_component(component)
        return len(tree_neighbors), replacement_links, probes

    def _delete_vertices(
        self,
        cells: Set[Cell],
        expiration: Mapping[Cell, int],
    ) -> Tuple[int, int, int]:
        """Delete one release's expired cores and repair each old component once."""

        if not cells:
            return 0, 0, 0
        affected_ids = sorted({self.component_of[cell] for cell in cells})
        affected_components = [
            set(self.component_members[component_id]) for component_id in affected_ids
        ]
        for component_id, members in zip(affected_ids, affected_components):
            self.component_members.pop(component_id)
            for member in members:
                self.component_of.pop(member, None)

        cuts = 0
        for cell in sorted(cells):
            tree_neighbors = list(self.tree_adj[cell])
            non_tree_neighbors = list(self.non_tree_adj[cell])
            cuts += len(tree_neighbors)
            for other in tree_neighbors:
                self._remove_tree_edge(cell, other)
            for other in non_tree_neighbors:
                self._remove_non_tree_edge(cell, other)
            self.active.remove(cell)

        replacements = probes = 0
        for old_members in affected_components:
            remaining = (old_members - cells) & self.active
            local_replacements, local_probes = self._repair(remaining, expiration)
            replacements += local_replacements
            probes += local_probes
            for component in self._forest_components(remaining):
                self._new_component(component)
        return cuts, replacements, probes

    def _insert_vertex(
        self,
        cell: Cell,
        expiration: Mapping[Cell, int],
    ) -> int:
        self.active.add(cell)
        current_id = self._new_component({cell})
        active_neighbors = [other for other in self.neighbors[cell] if other in self.active]
        by_component: Dict[int, List[Cell]] = {}
        for other in active_neighbors:
            if other == cell:
                continue
            by_component.setdefault(self.component_of[other], []).append(other)

        links = 0
        for component_id in sorted(by_component):
            candidates = by_component[component_id]
            chosen = max(
                candidates,
                key=lambda other: self._edge_horizon(_edge(cell, other), expiration),
            )
            self._add_tree_edge(cell, chosen)
            links += 1
            current_id = self._merge_component_ids(current_id, component_id)
            for other in candidates:
                if other != chosen:
                    self._add_non_tree_edge(cell, other)
        return links

    def rebuild(
        self,
        active: Iterable[Cell],
        expiration: Mapping[Cell, int] | None = None,
    ) -> ForestUpdate:
        """Construct a fresh expiration-prioritized spanning forest."""

        target = set(active)
        old_edges = set(self.tree_edges)
        self.active.clear()
        self.tree_edges.clear()
        self.non_tree_edges.clear()
        self.component_of.clear()
        self.component_members.clear()
        self.tree_adj = [set() for _ in self.neighbors]
        self.non_tree_adj = [set() for _ in self.neighbors]
        expiration = expiration or {}
        links = 0
        for cell in sorted(target):
            links += self._insert_vertex(cell, expiration)
        churn = len(old_edges.symmetric_difference(self.tree_edges))
        return ForestUpdate(
            added_vertices=len(target),
            removed_vertices=0,
            tree_links=links,
            tree_cuts=len(old_edges),
            replacement_links=0,
            replacement_probes=0,
            forest_churn=churn,
            active_vertices=len(self.active),
            tree_edges=len(self.tree_edges),
            non_tree_edges=len(self.non_tree_edges),
            mode="rebuild",
        )

    def update(
        self,
        target: Iterable[Cell],
        expiration: Mapping[Cell, int] | None = None,
    ) -> ForestUpdate:
        """Apply core insertions/deletions and return exact updated components."""

        target_set = set(target)
        expiration = expiration or {}
        added = target_set - self.active
        removed = self.active - target_set
        if not added and not removed:
            return ForestUpdate(
                added_vertices=0, removed_vertices=0, tree_links=0, tree_cuts=0,
                replacement_links=0, replacement_probes=0, forest_churn=0,
                active_vertices=len(self.active), tree_edges=len(self.tree_edges),
                non_tree_edges=len(self.non_tree_edges), mode="dynamic",
            )
        old_edges = set(self.tree_edges)
        cuts = replacements = probes = links = 0
        cuts, replacements, probes = self._delete_vertices(removed, expiration)
        for cell in sorted(added):
            links += self._insert_vertex(cell, expiration)
        if self.active != target_set:
            raise RuntimeError("dynamic forest active-set invariant failed")
        return ForestUpdate(
            added_vertices=len(added),
            removed_vertices=len(removed),
            tree_links=links,
            tree_cuts=cuts,
            replacement_links=replacements,
            replacement_probes=probes,
            forest_churn=len(old_edges.symmetric_difference(self.tree_edges)),
            active_vertices=len(self.active),
            tree_edges=len(self.tree_edges),
            non_tree_edges=len(self.non_tree_edges),
            mode="dynamic",
        )

    def components(self) -> List[Set[Cell]]:
        """Return current connected components in deterministic order."""

        parts = [set(part) for part in self.component_members.values()]
        return sorted(parts, key=lambda part: (-len(part), min(part)))

    def assert_matches_rebuild(self) -> None:
        """Raise if the maintained partition differs from full graph search."""

        remaining = set(self.active)
        expected: List[Set[Cell]] = []
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            component = {start}
            stack = [start]
            while stack:
                cell = stack.pop()
                for other in self.neighbors[cell]:
                    if other in remaining:
                        remaining.remove(other)
                        component.add(other)
                        stack.append(other)
            expected.append(component)
        actual_keys = {frozenset(part) for part in self.components()}
        expected_keys = {frozenset(part) for part in expected}
        if actual_keys != expected_keys:
            raise AssertionError(
                f"dynamic/rebuild connectivity mismatch: {actual_keys ^ expected_keys}"
            )

