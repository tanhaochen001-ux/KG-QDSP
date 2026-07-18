from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class GraphSplit:
    num_entities: int
    triples: np.ndarray
    edge_index: np.ndarray
    adjacency: list[np.ndarray]


def _read_map(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for fallback, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        fields = line.split()
        if fields:
            result[fields[0]] = int(fields[1]) if len(fields) > 1 else fallback
    return result


class InductiveDataset:
    """Load the standard GraIL layout: DIR and DIR_ind.

    The base graph supplies training queries.  The disjoint ``*_ind`` graph supplies
    validation/test queries, so no entity embedding can leak across the two graphs.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.ind_root = Path(f"{self.root}_ind")
        if not self.root.exists() or not self.ind_root.exists():
            raise FileNotFoundError(f"Expected both {self.root} and {self.ind_root}")

        self.relation2id = _read_map(self.root / "relations.txt")
        self.num_relations = len(self.relation2id)
        self.train_entities = _read_map(self.root / "entities.txt")
        self.ind_entities = _read_map(self.ind_root / "entities.txt")

        train = self._read_triples(self.root / "train.txt", self.train_entities)
        valid = self._read_triples(self.ind_root / "valid.txt", self.ind_entities)
        test = self._read_triples(self.ind_root / "test.txt", self.ind_entities)
        ind_facts = self._read_triples(self.ind_root / "train.txt", self.ind_entities)

        self.train_graph = self._make_graph(len(self.train_entities), train)
        self.ind_graph = self._make_graph(len(self.ind_entities), ind_facts)
        self.train_queries = self._with_inverse(train)
        self.valid_queries = self._with_inverse(valid)
        self.test_queries = self._with_inverse(test)
        self.filters = self._make_filters(ind_facts, valid, test)

    def _read_triples(self, path: Path, entities: dict[str, int]) -> np.ndarray:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            h, r, t = line.split()
            rows.append((entities[h], self.relation2id[r], entities[t]))
        return np.asarray(rows, dtype=np.int64).reshape(-1, 3)

    def _with_inverse(self, triples: np.ndarray) -> np.ndarray:
        inv = triples[:, [2, 1, 0]].copy()
        inv[:, 1] += self.num_relations
        return np.concatenate((triples, inv), axis=0)

    def _make_graph(self, n: int, triples: np.ndarray) -> GraphSplit:
        edges = self._with_inverse(triples)
        loops = np.stack((np.arange(n), np.full(n, 2 * self.num_relations), np.arange(n)), axis=1)
        edges = np.concatenate((edges, loops), axis=0)
        buckets: list[list[int]] = [[] for _ in range(n)]
        for eid, (h, _, _) in enumerate(edges):
            buckets[int(h)].append(eid)
        adjacency = [np.asarray(x, dtype=np.int64) for x in buckets]
        return GraphSplit(n, triples, edges, adjacency)

    def _make_filters(self, *parts: np.ndarray):
        filt = defaultdict(set)
        for triples in parts:
            for h, r, t in self._with_inverse(triples):
                filt[(int(h), int(r))].add(int(t))
        return filt

    def expand(self, graph: GraphSplit, nodes: torch.Tensor, device: torch.device,
               fanout: int = 0, exclude: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand a batch of (batch-id, entity-id) nodes by one hop."""
        rows = []
        nodes_np = nodes.detach().cpu().numpy()
        rng = np.random.default_rng()
        excluded = exclude.detach().cpu().numpy() if exclude is not None else None
        for old_idx, (bid, entity) in enumerate(nodes_np):
            ids = graph.adjacency[int(entity)]
            non_loop = ids[graph.edge_index[ids, 1] != 2 * self.num_relations]
            if excluded is not None:
                qh, qr, qt = excluded[int(bid)]
                edge_values = graph.edge_index[non_loop]
                direct = (edge_values[:, 0] == qh) & (edge_values[:, 1] == qr) & (edge_values[:, 2] == qt)
                inv_r = qr + self.num_relations if qr < self.num_relations else qr - self.num_relations
                inverse = (edge_values[:, 0] == qt) & (edge_values[:, 1] == inv_r) & (edge_values[:, 2] == qh)
                non_loop = non_loop[~(direct | inverse)]
            loop = ids[graph.edge_index[ids, 1] == 2 * self.num_relations]
            if fanout > 0 and len(non_loop) > fanout:
                non_loop = rng.choice(non_loop, fanout, replace=False)
            for eid in np.concatenate((non_loop, loop)):
                h, r, t = graph.edge_index[eid]
                rows.append((int(bid), int(h), int(r), int(t), old_idx))
        raw = torch.tensor(rows, dtype=torch.long, device=device)
        tail_nodes, tail_idx = torch.unique(raw[:, [0, 3]], dim=0, sorted=True, return_inverse=True)
        edges = torch.cat((raw, tail_idx[:, None]), dim=1)
        loop_mask = raw[:, 2] == 2 * self.num_relations
        old_to_new = torch.empty(nodes.size(0), dtype=torch.long, device=device)
        old_to_new[raw[loop_mask, 4]] = tail_idx[loop_mask]
        return tail_nodes, edges, old_to_new
