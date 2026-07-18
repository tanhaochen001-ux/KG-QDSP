from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import GraphSplit, InductiveDataset


# ============================================================
# Hyperbolic operations
# ============================================================

def artanh(x: torch.Tensor):
    x = x.clamp(-1 + 1e-5, 1 - 1e-5)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def project(x: torch.Tensor, c: float = 1.0, eps: float = 1e-5):
    norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    max_norm = (1.0 - eps) / (c ** 0.5)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale


def expmap0(u: torch.Tensor, c: float = 1.0, eps: float = 1e-5):
    sqrt_c = c ** 0.5
    norm_u = u.norm(dim=-1, keepdim=True).clamp_min(eps)
    gamma = torch.tanh(sqrt_c * norm_u) * u / (sqrt_c * norm_u)
    return project(gamma, c=c, eps=eps)


def logmap0(y: torch.Tensor, c: float = 1.0, eps: float = 1e-5):
    y = project(y, c=c, eps=eps)
    sqrt_c = c ** 0.5
    norm_y = y.norm(dim=-1, keepdim=True).clamp_min(eps)
    return artanh(sqrt_c * norm_y) * y / (sqrt_c * norm_y)


# ============================================================
# Euclidean relation-aware ADGNN
# ============================================================

class RelationAwareLayer(nn.Module):
    """Relation-aware query-conditioned propagation layer."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()

        self.message_encoder = nn.Sequential(
            nn.Linear(6 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

        self.relation_gate = nn.Sequential(
            nn.Linear(5 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        # Relation Relevance Prior:
        # explicitly estimates compatibility between edge relation and query relation.
        self.relation_prior = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        self.feature_gate = nn.Sequential(
            nn.Linear(4 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(6 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

        self.context_to_hidden = nn.Linear(dim, dim, bias=False)
        self.residual = nn.Linear(dim, dim, bias=False)

        self.hidden_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, context, edges, old_to_new, query, relation, num_nodes):
        batch = edges[:, 0]
        edge_relation = edges[:, 2]
        source = edges[:, 4]
        target = edges[:, 5]

        hs = hidden[source]
        cs = context[source]
        hr = relation(edge_relation)
        hq = query[batch]

        message_input = torch.cat(
            (hs, hr, hq, hs * hr, hr * hq, hr - hq),
            dim=-1,
        )
        raw_message = self.message_encoder(message_input)

        learned_gate = torch.sigmoid(
            self.relation_gate(
                torch.cat((hs, hr, hq, hs * hr, hr * hq), dim=-1)
            )
        )

        relation_prior = torch.sigmoid(
            self.relation_prior(
                torch.cat((hr, hq, hr * hq), dim=-1)
            )
        )

        rel_gate = learned_gate * relation_prior

        feat_gate = torch.sigmoid(
            self.feature_gate(
                torch.cat((raw_message, hq, raw_message * hq, hr * hq), dim=-1)
            )
        )

        message = raw_message * rel_gate * feat_gate

        context_input = torch.cat(
            (cs, raw_message, hr, hq, cs * hr, hr * hq),
            dim=-1,
        )
        context_message = self.context_encoder(context_input) * rel_gate

        aggregated = hidden.new_zeros((num_nodes, hidden.size(-1)))
        aggregated.index_add_(0, target, message)

        context_agg = hidden.new_zeros((num_nodes, hidden.size(-1)))
        context_agg.index_add_(0, target, context_message)

        degree = hidden.new_zeros((num_nodes, 1))
        degree.index_add_(0, target, torch.ones_like(rel_gate))

        aggregated = aggregated / degree.clamp_min(1).sqrt()
        context_agg = context_agg / degree.clamp_min(1).sqrt()

        previous_hidden = hidden.new_zeros((num_nodes, hidden.size(-1)))
        previous_hidden[old_to_new] = hidden

        previous_context = context.new_zeros((num_nodes, context.size(-1)))
        previous_context[old_to_new] = context

        new_context = F.gelu(previous_context + context_agg)
        new_context = self.dropout(self.context_norm(new_context))

        updated = (
            aggregated
            + self.residual(previous_hidden)
            + self.context_to_hidden(new_context)
        )
        updated = F.gelu(updated)
        updated = self.dropout(self.hidden_norm(updated))

        return updated, new_context


class EuclideanADGNN(nn.Module):
    """Relation-aware dynamic subgraph propagation network."""

    def __init__(
        self,
        dataset: InductiveDataset,
        hidden_dim=256,
        num_layers=4,
        dropout=0.1,
        fanout=0,
    ):
        super().__init__()

        self.dataset = dataset
        self.num_layers = num_layers
        self.fanout = fanout

        self.relation = nn.Embedding(2 * dataset.num_relations + 1, hidden_dim)

        self.query_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.layers = nn.ModuleList(
            [RelationAwareLayer(hidden_dim, dropout) for _ in range(num_layers)]
        )

        self.scorer = nn.Sequential(
            nn.Linear(5 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.depth_gate = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _layer_scores(self, nodes, hidden, context, query, batch_size, num_entities):
        hq = query[nodes[:, 0]]

        node_score = self.scorer(
            torch.cat((hidden, hq, hidden * hq, context, context * hq), dim=-1)
        ).squeeze(-1)

        flat_index = nodes[:, 0] * num_entities + nodes[:, 1]

        layer_scores = hidden.new_full((batch_size, num_entities), -1e9)
        layer_scores.view(-1).scatter_reduce_(
            0,
            flat_index,
            node_score,
            reduce="amax",
            include_self=True,
        )

        return layer_scores

    def _layer_weights(self, nodes, hidden, context, query, batch_size, num_entities):
        hq = query[nodes[:, 0]]

        node_weight = self.depth_gate(
            torch.cat((hidden, context, hq), dim=-1)
        ).squeeze(-1)

        flat_index = nodes[:, 0] * num_entities + nodes[:, 1]

        layer_weights = hidden.new_full((batch_size, num_entities), -1e9)
        layer_weights.view(-1).scatter_reduce_(
            0,
            flat_index,
            node_weight,
            reduce="amax",
            include_self=True,
        )

        return layer_weights

    def forward(
        self,
        graph: GraphSplit,
        heads: torch.Tensor,
        relations: torch.Tensor,
        tails: torch.Tensor | None = None,
    ):
        device = heads.device
        batch_size = heads.numel()

        query = self.query_projection(self.relation(relations))

        nodes = torch.stack(
            (torch.arange(batch_size, device=device), heads),
            dim=1,
        )

        hidden = query
        context = query

        layer_scores_list = []
        layer_weight_list = []

        exclude = (
            torch.stack((heads, relations, tails), dim=1)
            if tails is not None
            else None
        )

        for layer in self.layers:
            nodes, edges, old_to_new = self.dataset.expand(
                graph,
                nodes,
                device,
                self.fanout,
                exclude=exclude,
            )

            hidden, context = layer(
                hidden,
                context,
                edges,
                old_to_new,
                query,
                self.relation,
                nodes.size(0),
            )

            layer_scores_list.append(
                self._layer_scores(
                    nodes,
                    hidden,
                    context,
                    query,
                    batch_size,
                    graph.num_entities,
                )
            )

            layer_weight_list.append(
                self._layer_weights(
                    nodes,
                    hidden,
                    context,
                    query,
                    batch_size,
                    graph.num_entities,
                )
            )

        scores = layer_scores_list[0]
        for layer_scores in layer_scores_list[1:]:
            scores = torch.maximum(scores, layer_scores)

        return scores


# ============================================================
# Hyperbolic H-ADGNN for WN18RR
# ============================================================

class HyperbolicRelationLayer(nn.Module):
    """Hyperbolic relation-aware propagation layer."""

    def __init__(self, dim: int, dropout: float, curvature: float = 1.0):
        super().__init__()
        self.c = curvature

        self.message_encoder = nn.Sequential(
            nn.Linear(6 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

        self.relation_gate = nn.Sequential(
            nn.Linear(5 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        # Relation Relevance Prior in tangent space.
        self.relation_prior = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        self.feature_gate = nn.Sequential(
            nn.Linear(4 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(6 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

        self.context_to_hidden = nn.Linear(dim, dim, bias=False)
        self.residual = nn.Linear(dim, dim, bias=False)

        self.hidden_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, context, edges, old_to_new, query, relation, num_nodes):
        batch = edges[:, 0]
        edge_relation = edges[:, 2]
        source = edges[:, 4]
        target = edges[:, 5]

        hs = logmap0(hidden[source], c=self.c)
        cs = logmap0(context[source], c=self.c)
        hr = logmap0(relation(edge_relation), c=self.c)
        hq = logmap0(query[batch], c=self.c)

        message_input = torch.cat(
            (hs, hr, hq, hs * hr, hr * hq, hr - hq),
            dim=-1,
        )
        raw_message = self.message_encoder(message_input)

        learned_gate = torch.sigmoid(
            self.relation_gate(
                torch.cat((hs, hr, hq, hs * hr, hr * hq), dim=-1)
            )
        )

        relation_prior = torch.sigmoid(
            self.relation_prior(
                torch.cat((hr, hq, hr * hq), dim=-1)
            )
        )

        rel_gate = learned_gate * relation_prior

        feat_gate = torch.sigmoid(
            self.feature_gate(
                torch.cat((raw_message, hq, raw_message * hq, hr * hq), dim=-1)
            )
        )

        message = raw_message * rel_gate * feat_gate

        context_input = torch.cat(
            (cs, raw_message, hr, hq, cs * hr, hr * hq),
            dim=-1,
        )
        context_message = self.context_encoder(context_input) * rel_gate

        aggregated = hidden.new_zeros((num_nodes, hidden.size(-1)))
        aggregated.index_add_(0, target, message)

        context_agg = hidden.new_zeros((num_nodes, hidden.size(-1)))
        context_agg.index_add_(0, target, context_message)

        degree = hidden.new_zeros((num_nodes, 1))
        degree.index_add_(0, target, torch.ones_like(rel_gate))

        aggregated = aggregated / degree.clamp_min(1).sqrt()
        context_agg = context_agg / degree.clamp_min(1).sqrt()

        previous_hidden = hidden.new_zeros((num_nodes, hidden.size(-1)))
        previous_hidden[old_to_new] = logmap0(hidden, c=self.c)

        previous_context = context.new_zeros((num_nodes, context.size(-1)))
        previous_context[old_to_new] = logmap0(context, c=self.c)

        new_context_tan = F.gelu(previous_context + context_agg)
        new_context_tan = self.dropout(self.context_norm(new_context_tan))

        updated_tan = (
            aggregated
            + self.residual(previous_hidden)
            + self.context_to_hidden(new_context_tan)
        )
        updated_tan = F.gelu(updated_tan)
        updated_tan = self.dropout(self.hidden_norm(updated_tan))

        return expmap0(updated_tan, c=self.c), expmap0(new_context_tan, c=self.c)


class H_ADGNN(nn.Module):
    """Hyperbolic relation-aware ADGNN for WN18RR."""

    def __init__(
        self,
        dataset: InductiveDataset,
        hidden_dim=256,
        num_layers=4,
        dropout=0.1,
        fanout=0,
        curvature=1.0,
    ):
        super().__init__()

        self.dataset = dataset
        self.num_layers = num_layers
        self.fanout = fanout
        self.c = curvature

        self.relation_euclidean = nn.Embedding(2 * dataset.num_relations + 1, hidden_dim)

        self.query_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.layers = nn.ModuleList(
            [
                HyperbolicRelationLayer(hidden_dim, dropout, curvature)
                for _ in range(num_layers)
            ]
        )

        self.scorer = nn.Sequential(
            nn.Linear(6 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.depth_gate = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def relation(self, relation_ids):
        r = self.relation_euclidean(relation_ids)
        r = self.query_projection(r)
        return expmap0(r, c=self.c)

    def _layer_scores(self, nodes, hidden, context, query, batch_size, num_entities):
        h = logmap0(hidden, c=self.c)
        cxt = logmap0(context, c=self.c)
        q = logmap0(query[nodes[:, 0]], c=self.c)

        dist_hq = -(h - q).pow(2)

        node_score = self.scorer(
            torch.cat((h, q, h * q, cxt, cxt * q, dist_hq), dim=-1)
        ).squeeze(-1)

        flat_index = nodes[:, 0] * num_entities + nodes[:, 1]

        layer_scores = hidden.new_full((batch_size, num_entities), -1e9)
        layer_scores.view(-1).scatter_reduce_(
            0,
            flat_index,
            node_score,
            reduce="amax",
            include_self=True,
        )

        return layer_scores

    def _layer_weights(self, nodes, hidden, context, query, batch_size, num_entities):
        h = logmap0(hidden, c=self.c)
        cxt = logmap0(context, c=self.c)
        q = logmap0(query[nodes[:, 0]], c=self.c)

        node_weight = self.depth_gate(torch.cat((h, cxt, q), dim=-1)).squeeze(-1)

        flat_index = nodes[:, 0] * num_entities + nodes[:, 1]

        layer_weights = hidden.new_full((batch_size, num_entities), -1e9)
        layer_weights.view(-1).scatter_reduce_(
            0,
            flat_index,
            node_weight,
            reduce="amax",
            include_self=True,
        )

        return layer_weights

    def forward(
        self,
        graph: GraphSplit,
        heads: torch.Tensor,
        relations: torch.Tensor,
        tails: torch.Tensor | None = None,
    ):
        device = heads.device
        batch_size = heads.numel()

        query = self.relation(relations)

        nodes = torch.stack(
            (torch.arange(batch_size, device=device), heads),
            dim=1,
        )

        hidden = query
        context = query

        layer_scores_list = []
        layer_weight_list = []

        exclude = (
            torch.stack((heads, relations, tails), dim=1)
            if tails is not None
            else None
        )

        for layer in self.layers:
            nodes, edges, old_to_new = self.dataset.expand(
                graph,
                nodes,
                device,
                self.fanout,
                exclude=exclude,
            )

            hidden, context = layer(
                hidden,
                context,
                edges,
                old_to_new,
                query,
                self.relation,
                nodes.size(0),
            )

            layer_scores_list.append(
                self._layer_scores(
                    nodes,
                    hidden,
                    context,
                    query,
                    batch_size,
                    graph.num_entities,
                )
            )

            layer_weight_list.append(
                self._layer_weights(
                    nodes,
                    hidden,
                    context,
                    query,
                    batch_size,
                    graph.num_entities,
                )
            )

        # WN18RR: max fusion is more stable because useful evidence may appear
        # at a specific hop and soft fusion can dilute the strongest signal.
        scores = layer_scores_list[0]
        for layer_scores in layer_scores_list[1:]:
            scores = torch.maximum(scores, layer_scores)

        return scores


# ============================================================
# Auto wrapper
# ============================================================

class ADGNN(nn.Module):
    """Auto-select Euclidean ADGNN or Hyperbolic ADGNN by dataset name."""

    def __init__(
        self,
        dataset: InductiveDataset,
        hidden_dim=256,
        num_layers=4,
        dropout=0.1,
        fanout=0,
    ):
        super().__init__()

        data_name = str(
            getattr(dataset, "root", "")
            or getattr(dataset, "data_dir", "")
            or getattr(dataset, "path", "")
            or getattr(dataset, "name", "")
        ).lower()

        if "wn18rr" in data_name:
            print("WN18RR detected: using Hyperbolic ADGNN")
            self.model = H_ADGNN(
                dataset,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                fanout=fanout,
                curvature=1.0,
            )
        else:
            print("Using Euclidean Relation-aware ADGNN")
            self.model = EuclideanADGNN(
                dataset,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                fanout=fanout,
            )

    def forward(self, graph, heads, relations, tails=None):
        return self.model(graph, heads, relations, tails)