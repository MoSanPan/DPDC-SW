"""Maintain connectivity on the private core-cell graph.

The forest stores tree edges and retrieves other neighbors from public
geometry as needed. After deleting inactive vertices, interleaved searches
identify fragments for replacement-edge probes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

Cell = int
Edge = Tuple[Cell, Cell]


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

    ``neighbors`` is fixed public undirected geometry.  An edge exists exactly
    when both endpoints are active and each appears in the other's public
    neighbor list, so non-tree edges are queried implicitly without maintaining
    explicit non-tree adjacency sets. Expiration scores rank valid edges.
    They can change the forest shape and repair cost while preserving the
    connected-component partition.
    """

    def __init__(
        self,
        neighbors: Sequence[Sequence[Cell]],
        *,
        trusted_neighbors: bool = False,
    ):
        if trusted_neighbors:
            self.neighbors = neighbors  # type: ignore[assignment]
        else:
            self.neighbors = tuple(
                tuple(sorted({other for other in local if other != cell}))
                for cell, local in enumerate(neighbors)
            )
        n = len(self.neighbors)
        self.active: Set[Cell] = set()
        self.tree_adj: List[Optional[List[Cell]]] = [None] * n
        self.component_of: List[int] = [-1] * n
        self.component_members: Dict[int, Set[Cell]] = {}
        self._tree_edge_count = 0
        self._active_edge_count = 0
        self._next_component_id = 0

    def _new_component(self, members: Iterable[Cell]) -> int:
        component = set(members)
        component_id = self._next_component_id
        self._next_component_id += 1
        self.component_members[component_id] = component
        comp_of = self.component_of
        for cell in component:
            comp_of[cell] = component_id
        return component_id

    def _add_tree_edge(self, u: Cell, v: Cell) -> None:
        self.tree_adj[u].append(v)  # type: ignore[union-attr]
        self.tree_adj[v].append(u)  # type: ignore[union-attr]
        self._tree_edge_count += 1

    def _lockstep_small_fragments(
        self,
        cut_endpoints: Set[Cell],
    ) -> List[Set[Cell]]:
        """Record all but at most one fragment after a cut.

        Each surviving cut endpoint starts a breadth-first search. Searches
        merge on contact and stop once at most one group remains active.
        The residual fragment may have been visited and need not be largest.
        """

        m = len(cut_endpoints)
        if m <= 1:
            return []

        tree_adj = self.tree_adj

        # Fast path for the most common internal cut: 2 surviving tree neighbors.
        if m == 2:
            a, b = sorted(cut_endpoints)
            q0: deque[Cell] = deque((a,))
            q1: deque[Cell] = deque((b,))
            m0: Set[Cell] = {a}
            m1: Set[Cell] = {b}
            while q0 and q1:
                u = q0.popleft()
                for v in tree_adj[u]:  # type: ignore[union-attr]
                    if v in m1:
                        return []  # Still connected in the surviving forest.
                    if v not in m0:
                        m0.add(v)
                        q0.append(v)
                if not q0:
                    return [m0]
                u = q1.popleft()
                for v in tree_adj[u]:  # type: ignore[union-attr]
                    if v in m0:
                        return []
                    if v not in m1:
                        m1.add(v)
                        q1.append(v)
                if not q1:
                    return [m1]
            return [m0] if not q0 else [m1]

        seeds = sorted(cut_endpoints)
        parent = list(range(m))
        frontiers: List[Optional[deque[Cell]]] = [deque((seeds[k],)) for k in range(m)]
        members: List[Optional[Set[Cell]]] = [{seeds[k]} for k in range(m)]
        visited_by: Dict[Cell, int] = {seeds[k]: k for k in range(m)}
        is_alive = [True] * m
        alive_roots: List[int] = list(range(m))
        alive_count = m
        finished: List[Set[Cell]] = []

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        while alive_count > 1:
            next_alive: List[int] = []
            for root in alive_roots:
                if not is_alive[root]:
                    continue
                if alive_count <= 1:
                    next_alive.append(root)
                    continue
                q = frontiers[root]
                if not q:
                    is_alive[root] = False
                    alive_count -= 1
                    finished.append(members[root])  # type: ignore[arg-type]
                    members[root] = None
                    frontiers[root] = None
                    continue
                u = q.popleft()
                cur_root = root
                cur_members = members[cur_root]
                cur_q = q
                for v in tree_adj[u]:  # type: ignore[union-attr]
                    owner = visited_by.get(v)
                    if owner is None:
                        visited_by[v] = cur_root
                        cur_members.add(v)  # type: ignore[union-attr]
                        cur_q.append(v)  # type: ignore[union-attr]
                    else:
                        other_root = find(owner)
                        if other_root != cur_root:
                            # Merge smaller into larger.
                            ra, rb = cur_root, other_root
                            ma = members[ra]
                            mb = members[rb]
                            if len(ma) < len(mb):  # type: ignore[arg-type]
                                ra, rb = rb, ra
                                ma, mb = mb, ma
                            parent[rb] = ra
                            ma.update(mb)  # type: ignore[union-attr,arg-type]
                            frontiers[ra].extend(frontiers[rb])  # type: ignore[union-attr,arg-type]
                            members[rb] = None
                            frontiers[rb] = None
                            is_alive[rb] = False
                            alive_count -= 1
                            cur_root = ra
                            cur_members = ma
                            cur_q = frontiers[ra]
                            if alive_count <= 1:
                                break
                if alive_count <= 1:
                    if is_alive[cur_root]:
                        next_alive.append(cur_root)
                    continue
                if is_alive[cur_root]:
                    if not cur_q:
                        is_alive[cur_root] = False
                        alive_count -= 1
                        finished.append(cur_members)  # type: ignore[arg-type]
                        members[cur_root] = None
                        frontiers[cur_root] = None
                    elif cur_root == root:
                        next_alive.append(cur_root)
            if alive_count > 1:
                alive_roots = [r for r in range(m) if is_alive[r]] if not next_alive else next_alive
                # Include any surviving roots that merged into a root already processed.
                if len(alive_roots) != alive_count:
                    alive_roots = [r for r in range(m) if is_alive[r]]

        if alive_count == 0 and finished:
            largest_idx = max(range(len(finished)), key=lambda i: len(finished[i]))
            finished.pop(largest_idx)
        return finished

    def _repair_component_lockstep(
        self,
        component_id: int,
        cut_endpoints: Set[Cell],
        expiration: Dict[Cell, int],
        expiration_provider: Callable[[Set[Cell]], Mapping[Cell, int]] | None,
    ) -> Tuple[int, int]:
        """Reconnect fragments by probing neighbors of recorded cells."""

        comp_members = self.component_members[component_id]
        if not comp_members:
            del self.component_members[component_id]
            return 0, 0

        small_frags = self._lockstep_small_fragments(cut_endpoints)
        if not small_frags:
            return 0, 0

        neighbors = self.neighbors
        comp_of = self.component_of
        exp_aware = expiration_provider is not None or bool(expiration)
        num_small = len(small_frags)

        # A single recorded fragment needs at most one replacement edge.
        if num_small == 1:
            frag0 = small_frags[0]
            probes = 0
            if not exp_aware:
                # Without ranking, the first edge to the residual fragment
                # suffices to restore connectivity.
                for u in frag0:
                    for v in neighbors[u]:
                        if comp_of[v] >= 0:
                            probes += 1
                            if v not in frag0:
                                self._add_tree_edge(u, v)
                                return 1, probes
                comp_members.difference_update(frag0)
                self._new_component(frag0)
                if not comp_members:
                    del self.component_members[component_id]
                return 0, probes

            cands: List[Edge] = []
            for u in frag0:
                for v in neighbors[u]:
                    if comp_of[v] >= 0:
                        probes += 1
                        if v not in frag0:
                            cands.append((u, v) if u < v else (v, u))
            if not cands:
                comp_members.difference_update(frag0)
                self._new_component(frag0)
                if not comp_members:
                    del self.component_members[component_id]
                return 0, probes
            if len(cands) == 1:
                u, v = cands[0]
                self._add_tree_edge(u, v)
                return 1, probes
            if expiration_provider is not None:
                needed = {
                    cell for edge in cands for cell in edge if cell not in expiration
                }
                if needed:
                    expiration.update(expiration_provider(needed))
            exp_get = expiration.get
            best_u, best_v = cands[0]
            eu = exp_get(best_u, 0)
            ev = exp_get(best_v, 0)
            best_h = eu if eu < ev else ev
            for u, v in cands[1:]:
                eu = exp_get(u, 0)
                ev = exp_get(v, 0)
                h = eu if eu < ev else ev
                if h > best_h or (h == best_h and (u < best_u or (u == best_u and v < best_v))):
                    best_h = h
                    best_u = u
                    best_v = v
            self._add_tree_edge(best_u, best_v)
            return 1, probes

        main_idx = num_small  # Reserve the last index for the residual fragment.
        small_frag_of: Dict[Cell, int] = {}
        for idx, frag in enumerate(small_frags):
            for cell in frag:
                small_frag_of[cell] = idx

        # Each crossing edge has an endpoint in a recorded fragment.
        # Emit it once from the fragment with the lower index.
        candidates: List[Edge] = []
        probes = 0
        frag_get = small_frag_of.get
        for idx, frag in enumerate(small_frags):
            for u in frag:
                for v in neighbors[u]:
                    if comp_of[v] >= 0:
                        probes += 1
                        fv = frag_get(v, main_idx)
                        if idx < fv:
                            candidates.append((u, v) if u < v else (v, u))

        total_frags = num_small + 1
        parent = list(range(total_frags))
        size = [len(frag) for frag in small_frags] + [
            max(1, len(comp_members) - len(small_frag_of))
        ]

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        replacement_links = 0
        if candidates:
            if len(candidates) > 1 and exp_aware:
                if expiration_provider is not None:
                    needed = {
                        cell
                        for edge in candidates
                        for cell in edge
                        if cell not in expiration
                    }
                    if needed:
                        expiration.update(expiration_provider(needed))
                exp_get = expiration.get
                candidates.sort(
                    key=lambda edge: (
                        min(exp_get(edge[0], 0), exp_get(edge[1], 0)),
                        -edge[0],
                        -edge[1],
                    ),
                    reverse=True,
                )
            for u, v in candidates:
                fu = find(frag_get(u, main_idx))
                fv = find(frag_get(v, main_idx))
                if fu != fv:
                    if size[fu] < size[fv]:
                        fu, fv = fv, fu
                    parent[fv] = fu
                    size[fu] += size[fv]
                    self._add_tree_edge(u, v)
                    replacement_links += 1
                    if replacement_links == num_small:
                        break

        # The group containing the residual fragment keeps its identifier.
        # Only detached groups need new membership entries.
        main_root = find(main_idx)
        detached_groups: Dict[int, Set[Cell]] = {}
        for idx, frag in enumerate(small_frags):
            root = find(idx)
            if root != main_root:
                detached_groups.setdefault(root, set()).update(frag)

        for new_members in detached_groups.values():
            comp_members.difference_update(new_members)
            self._new_component(new_members)
        if not comp_members:
            del self.component_members[component_id]

        return replacement_links, probes

    def _delete_vertices(
        self,
        cells: Set[Cell],
        expiration: Dict[Cell, int],
        expiration_provider: Callable[[Set[Cell]], Mapping[Cell, int]] | None = None,
    ) -> Tuple[int, int, int]:
        """Peel leaves, remove the remaining inactive cells, and repair the forest."""

        if not cells:
            return 0, 0, 0

        remaining_deletes = set(cells)
        cuts = 0
        tree_adj = self.tree_adj
        comp_of = self.component_of
        comp_members_map = self.component_members
        neighbors = self.neighbors
        active = self.active

        # Fast path 1: iteratively peel deleted vertices with tree degree <= 1.
        leaf_queue = [
            cell for cell in sorted(remaining_deletes) if len(tree_adj[cell]) <= 1  # type: ignore[arg-type]
        ]
        while leaf_queue:
            cell = leaf_queue.pop()
            if cell not in remaining_deletes:
                continue
            adj_cell = tree_adj[cell]
            if len(adj_cell) > 1:  # type: ignore[arg-type]
                continue
            remaining_deletes.remove(cell)
            cid = comp_of[cell]
            comp_of[cell] = -1
            active.remove(cell)
            members = comp_members_map[cid]
            members.remove(cell)
            if not members:
                del comp_members_map[cid]

            deg = 0
            for other in neighbors[cell]:
                if comp_of[other] >= 0:
                    deg += 1
            self._active_edge_count -= deg

            tree_adj[cell] = None
            if adj_cell:
                other = adj_cell[0]
                tree_adj[other].remove(cell)  # type: ignore[union-attr]
                cuts += 1
                self._tree_edge_count -= 1
                if other in remaining_deletes and len(tree_adj[other]) <= 1:  # type: ignore[arg-type]
                    leaf_queue.append(other)

        if not remaining_deletes:
            return cuts, 0, 0

        # Group pending internal deletions by component before repair.
        deletes_by_comp: Dict[int, Set[Cell]] = {}
        for cell in remaining_deletes:
            cid = comp_of[cell]
            deletes_by_comp.setdefault(cid, set()).add(cell)

        replacements = probes = 0
        for cid in sorted(deletes_by_comp):
            comp_dels = deletes_by_comp[cid]
            comp_members = comp_members_map[cid]
            cut_endpoints: Set[Cell] = set()
            for cell in sorted(comp_dels):
                comp_of[cell] = -1
                active.remove(cell)
                comp_members.discard(cell)

                deg = 0
                for other in neighbors[cell]:
                    if comp_of[other] >= 0:
                        deg += 1
                self._active_edge_count -= deg

                adj_cell = tree_adj[cell]
                tree_adj[cell] = None
                k = len(adj_cell)  # type: ignore[arg-type]
                cuts += k
                self._tree_edge_count -= k
                for other in adj_cell:  # type: ignore[union-attr]
                    tree_adj[other].remove(cell)  # type: ignore[union-attr]
                    if other not in comp_dels:
                        cut_endpoints.add(other)

            local_rep, local_probes = self._repair_component_lockstep(
                cid, cut_endpoints, expiration, expiration_provider
            )
            replacements += local_rep
            probes += local_probes

        return cuts, replacements, probes

    def _insert_vertex(
        self,
        cell: Cell,
        expiration: Mapping[Cell, int],
    ) -> int:
        comp_of = self.component_of
        first_cid = -1
        first_best = -1
        first_h = -1
        by_component: Optional[Dict[int, Tuple[Cell, int]]] = None
        deg_active = 0

        if expiration:
            exp_get = expiration.get
            for other in self.neighbors[cell]:
                cid = comp_of[other]
                if cid < 0:
                    continue
                deg_active += 1
                h = exp_get(other, 0)
                if first_cid < 0:
                    first_cid = cid
                    first_best = other
                    first_h = h
                elif by_component is None:
                    if cid == first_cid:
                        if h > first_h:
                            first_h = h
                            first_best = other
                    else:
                        by_component = {
                            first_cid: (first_best, first_h),
                            cid: (other, h),
                        }
                else:
                    prev = by_component.get(cid)
                    if prev is None or h > prev[1]:
                        by_component[cid] = (other, h)
        else:
            for other in self.neighbors[cell]:
                cid = comp_of[other]
                if cid < 0:
                    continue
                deg_active += 1
                if first_cid < 0:
                    first_cid = cid
                    first_best = other
                elif by_component is None:
                    if cid != first_cid:
                        by_component = {
                            first_cid: (first_best, 0),
                            cid: (other, 0),
                        }
                elif cid not in by_component:
                    by_component[cid] = (other, 0)

        self._active_edge_count += deg_active
        self.active.add(cell)
        adj_cell: List[Cell] = []
        self.tree_adj[cell] = adj_cell

        # Case 0: isolated new core cell.
        if first_cid < 0:
            self._new_component((cell,))
            return 0

        # Case 1 (most common): touches exactly one existing component.
        if by_component is None:
            adj_cell.append(first_best)
            self.tree_adj[first_best].append(cell)  # type: ignore[union-attr]
            self._tree_edge_count += 1
            self.component_members[first_cid].add(cell)
            comp_of[cell] = first_cid
            return 1

        # Case 2: merges two or more existing components.
        comp_members_map = self.component_members
        host_cid = max(by_component, key=lambda cid: len(comp_members_map[cid]))
        host_members = comp_members_map[host_cid]
        host_members.add(cell)
        comp_of[cell] = host_cid

        links = 0
        tree_adj = self.tree_adj
        for cid in sorted(by_component):
            chosen = by_component[cid][0]
            adj_cell.append(chosen)
            tree_adj[chosen].append(cell)  # type: ignore[union-attr]
            links += 1
            if cid != host_cid:
                other_members = comp_members_map.pop(cid)
                host_members.update(other_members)
                for member in other_members:
                    comp_of[member] = host_cid
        self._tree_edge_count += links
        return links

    def _current_tree_edges(self) -> Set[Edge]:
        return {
            (u, v)
            for u, adj in enumerate(self.tree_adj)
            if adj is not None
            for v in adj
            if u < v
        }

    def rebuild(
        self,
        active: Iterable[Cell],
        expiration: Mapping[Cell, int] | None = None,
    ) -> ForestUpdate:
        """Construct a fresh expiration-prioritized spanning forest."""

        target = set(active)
        old_edges = self._current_tree_edges()
        n = len(self.neighbors)
        self.active.clear()
        self.component_members.clear()
        self.tree_adj = [None] * n
        self.component_of = [-1] * n
        self._tree_edge_count = 0
        self._active_edge_count = 0
        exp_dict = dict(expiration) if expiration else {}
        links = 0
        for cell in sorted(target):
            links += self._insert_vertex(cell, exp_dict)
        churn = len(old_edges.symmetric_difference(self._current_tree_edges()))
        return ForestUpdate(
            added_vertices=len(target),
            removed_vertices=0,
            tree_links=links,
            tree_cuts=len(old_edges),
            replacement_links=0,
            replacement_probes=0,
            forest_churn=churn,
            active_vertices=len(self.active),
            tree_edges=self._tree_edge_count,
            non_tree_edges=max(0, self._active_edge_count - self._tree_edge_count),
            mode="rebuild",
        )

    def update(
        self,
        target: Iterable[Cell],
        expiration: Mapping[Cell, int] | None = None,
        expiration_provider: Callable[[Set[Cell]], Mapping[Cell, int]] | None = None,
    ) -> ForestUpdate:
        """Apply core insertions and deletions and report update diagnostics."""

        target_set = set(target)
        added = target_set - self.active
        removed = self.active - target_set
        if not added and not removed:
            return ForestUpdate(
                added_vertices=0, removed_vertices=0, tree_links=0, tree_cuts=0,
                replacement_links=0, replacement_probes=0, forest_churn=0,
                active_vertices=len(self.active), tree_edges=self._tree_edge_count,
                non_tree_edges=max(0, self._active_edge_count - self._tree_edge_count),
                mode="dynamic",
            )
        exp_dict: Dict[Cell, int] = dict(expiration) if expiration else {}
        cuts, replacements, probes = self._delete_vertices(
            removed, exp_dict, expiration_provider
        )

        # Score all missing insertion neighbors in one batch.
        if expiration_provider is not None and added:
            neighbors = self.neighbors
            needed_insert: Set[Cell] = set()
            for cell in added:
                needed_insert.update(neighbors[cell])
            needed_insert &= target_set
            if exp_dict:
                needed_insert.difference_update(exp_dict)
            if needed_insert:
                exp_dict.update(expiration_provider(needed_insert))

        links = 0
        for cell in sorted(added):
            links += self._insert_vertex(cell, exp_dict)
        if len(self.active) != len(target_set):
            raise RuntimeError("dynamic forest active-set invariant failed")
        return ForestUpdate(
            added_vertices=len(added),
            removed_vertices=len(removed),
            tree_links=links,
            tree_cuts=cuts,
            replacement_links=replacements,
            replacement_probes=probes,
            forest_churn=cuts + replacements + links,
            active_vertices=len(self.active),
            tree_edges=self._tree_edge_count,
            non_tree_edges=max(0, self._active_edge_count - self._tree_edge_count),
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
