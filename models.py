import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_scatter import scatter


MIN_CURVATURE = 1e-6
MIN_NORM = 1e-15
BALL_EPS = {
    torch.float32: 4e-3,
    torch.float64: 1e-5,
}


def safe_curvature(c):
    if not torch.is_tensor(c):
        c = torch.tensor(c)
    return c.clamp_min(MIN_CURVATURE)


class Artanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(-1 + 1e-5, 1 - 1e-5)
        ctx.save_for_backward(x)
        dtype = x.dtype
        x = x.double()
        return (torch.log_(1 + x).sub_(torch.log_(1 - x))).mul_(0.5).to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output / (1 - x ** 2)


def artanh(x):
    return Artanh.apply(x)


def tanh(x):
    return x.clamp(-15, 15).tanh()


def project(x, c):
    c = safe_curvature(c).type_as(x)
    norm = x.norm(dim=-1, p=2, keepdim=True).clamp_min(MIN_NORM)
    eps = BALL_EPS.get(x.dtype, 4e-3)
    maxnorm = (1 - eps) / (c ** 0.5)
    cond = norm > maxnorm
    projected = x / norm * maxnorm
    return torch.where(cond, projected, x)


def expmap0(u, c=1):
    c = safe_curvature(c).type_as(u)
    sqrt_c = c ** 0.5
    u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(MIN_NORM)
    gamma = tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
    return project(gamma, c)


def logmap0(y, c):
    c = safe_curvature(c).type_as(y)
    y = project(y, c)
    sqrt_c = c ** 0.5
    y_norm = y.norm(dim=-1, p=2, keepdim=True).clamp_min(MIN_NORM)
    return y / y_norm / sqrt_c * artanh(sqrt_c * y_norm)


def mobius_add(x, y, c):
    c = safe_curvature(c).type_as(x)
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True)
    xy = torch.sum(x * y, dim=-1, keepdim=True)

    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2

    return num / denom.clamp_min(MIN_NORM)


class GNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, attn_dim, n_rel, act=lambda x: x):
        super(GNNLayer, self).__init__()

        self.n_rel = n_rel
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act

        self.rela_embed = nn.Embedding(2 * n_rel + 1, in_dim)

        self.Ws_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wqr_attn = nn.Linear(in_dim, attn_dim)
        self.W_attn = nn.Linear(attn_dim, 1, bias=False)

        self.W_h = nn.Linear(in_dim, out_dim, bias=False)

        # 保持原 sample 版本：固定小曲率
        self.curvature = torch.tensor(MIN_CURVATURE, requires_grad=False)

    def forward(self, q_sub, q_rel, hidden, edges, n_node, old_nodes_new_idx):
        # edges: [batch_idx, head, rela, tail, old_idx, new_idx]
        sub = edges[:, 4]
        rel = edges[:, 2]
        obj = edges[:, 5]

        hs = hidden[sub]
        hr = self.rela_embed(rel)

        r_idx = edges[:, 0]
        h_qr = self.rela_embed(q_rel)[r_idx]

        # 原 sample 版本注意力：source + edge relation + query relation
        mess1 = hs
        alpha = torch.sigmoid(
            self.W_attn(
                torch.relu(
                    self.Ws_attn(mess1)
                    + self.Wr_attn(hr)
                    + self.Wqr_attn(h_qr)
                )
            )
        )

        # 原 sample 版本双曲消息传递
        hr = expmap0(hr, self.curvature.to(hr.device))
        hs = expmap0(hs, self.curvature.to(hs.device))

        mess = project(
            mobius_add(hs, hr, self.curvature.to(hs.device)),
            self.curvature.to(hs.device),
        )

        mess = logmap0(mess, self.curvature.to(mess.device))

        message = mess * alpha

        message_agg = scatter(
            message,
            index=obj,
            dim=0,
            dim_size=n_node,
            reduce="sum",
        )

        hidden_new = self.W_h(message_agg)
        hidden_new = expmap0(hidden_new, self.curvature.to(hidden_new.device))
        hidden_new = self.act(hidden_new)
        hidden_new = logmap0(hidden_new, self.curvature.to(hidden_new.device))

        return hidden_new


class GNNModel(nn.Module):
    def __init__(self, params, loader):
        super(GNNModel, self).__init__()

        self.n_layer = params.n_layer
        self.init_dim = params.init_dim
        self.hidden_dim = params.hidden_dim
        self.attn_dim = params.attn_dim
        self.n_rel = params.n_rel
        self.loader = loader
        self.increase = params.increase
        self.topk = params.topk

        data_name = str(getattr(loader, "trans_dir", "")).lower()
        self.is_nell = "nell" in data_name

        acts = {
            "relu": nn.ReLU(),
            "tanh": torch.tanh,
            "idd": lambda x: x,
        }

        act = acts[params.act]
        dropout = params.dropout

        self.layers = []
        self.Ws_layers = []

        # 只给 NELL 加关系感知采样层
        if self.is_nell:
            self.Wq_layers = []

        for _ in range(self.n_layer):
            self.layers.append(
                GNNLayer(
                    self.hidden_dim,
                    self.hidden_dim,
                    self.attn_dim,
                    self.n_rel,
                    act=act,
                )
            )

            # 原 sample 采样分数
            self.Ws_layers.append(
                nn.Linear(self.hidden_dim, 1, bias=False)
            )

            # NELL 专用：关系感知采样
            if self.is_nell:
                self.Wq_layers.append(
                    nn.Linear(3 * self.hidden_dim, 1, bias=False)
                )

        self.layers = nn.ModuleList(self.layers)
        self.Ws_layers = nn.ModuleList(self.Ws_layers)

        if self.is_nell:
            self.Wq_layers = nn.ModuleList(self.Wq_layers)

        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(self.hidden_dim, self.hidden_dim)

        # 其他数据集保持原 sample 最终打分
        self.W_final = nn.Linear(self.hidden_dim, 1, bias=False)

        # NELL 专用：轻量关系感知最终打分
        if self.is_nell:
            self.W_rel_final = nn.Linear(3 * self.hidden_dim, 1, bias=False)
            print("NELL detected: using relation-aware sampling and scoring")
        else:
            print("Using original sample model")

    def soft_to_hard(self, i, hidden, nodes, n_ent, batch_size, old_nodes_new_idx, q_rel=None):
        n_node = len(nodes)
        device = hidden.device

        bool_diff_node_idx = torch.ones(
            n_node,
            dtype=torch.bool,
            device=device,
        )

        bool_diff_node_idx[old_nodes_new_idx] = False
        bool_same_node_idx = ~bool_diff_node_idx

        diff_nodes = nodes[bool_diff_node_idx]
        diff_hidden = hidden[bool_diff_node_idx]

        if diff_nodes.size(0) == 0:
            return hidden, bool_same_node_idx

        # 原 sample 节点重要性分数
        node_score = self.Ws_layers[i](
            diff_hidden.detach()
        ).squeeze(-1)

        # 只在 NELL 上加入关系感知采样
        if self.is_nell and q_rel is not None:
            q_rel_emb_all = self.layers[i].rela_embed(q_rel)
            q_rel_emb = q_rel_emb_all[diff_nodes[:, 0]]

            sample_input = torch.cat(
                [diff_hidden, q_rel_emb, diff_hidden * q_rel_emb],
                dim=-1,
            )

            rel_score = self.Wq_layers[i](
                sample_input.detach()
            ).squeeze(-1)

            # 轻量关系感知，不完全替代原采样
            diff_node_logits = 0.7 * node_score + 0.3 * rel_score
        else:
            diff_node_logits = node_score

        soft_all = torch.full(
            (batch_size, n_ent),
            float("-inf"),
            device=device,
        )

        soft_all[diff_nodes[:, 0], diff_nodes[:, 1]] = diff_node_logits
        soft_all = F.softmax(soft_all, dim=-1)

        k = min(self.topk, n_ent)

        _, argtopk = torch.topk(
            soft_all,
            k=k,
            dim=-1,
        )

        r_idx = torch.arange(
            batch_size,
            device=device,
        ).unsqueeze(1).repeat(1, k)

        hard_all = torch.zeros(
            (batch_size, n_ent),
            dtype=torch.bool,
            device=device,
        )

        hard_all[r_idx, argtopk] = True

        bool_sampled_diff_nodes = hard_all[
            diff_nodes[:, 0],
            diff_nodes[:, 1],
        ]

        diff_idx = torch.nonzero(
            bool_diff_node_idx,
            as_tuple=False,
        ).squeeze(1)

        sampled_idx = diff_idx[bool_sampled_diff_nodes]

        # 修复原 sample 的隐藏 bug：避免 hidden[mask][mask2] 这种副本写法
        scale_all = torch.ones(
            hidden.size(0),
            1,
            device=device,
            dtype=hidden.dtype,
        )

        if sampled_idx.numel() > 0:
            diff_weight = self.topk * soft_all[
                diff_nodes[:, 0],
                diff_nodes[:, 1],
            ]

            sampled_weight = diff_weight[bool_sampled_diff_nodes]

            scale = (
                1
                - sampled_weight.detach()
                + sampled_weight
            ).unsqueeze(1)

            scale_all = scale_all.scatter(
                0,
                sampled_idx.unsqueeze(1),
                scale,
            )

        hidden = hidden * scale_all

        bool_same_node_idx[diff_idx] = bool_sampled_diff_nodes

        return hidden, bool_same_node_idx

    def forward(self, subs, rels, mode="transductive"):
        n = len(subs)

        n_ent = (
            self.loader.n_ent
            if mode == "transductive"
            else self.loader.n_ent_ind
        )

        q_sub = torch.LongTensor(subs).cuda()
        q_rel = torch.LongTensor(rels).cuda()

        h0 = torch.zeros(
            (1, n, self.hidden_dim)
        ).cuda()

        nodes = torch.cat(
            [
                torch.arange(n).unsqueeze(1).cuda(),
                q_sub.unsqueeze(1),
            ],
            dim=1,
        )

        hidden = torch.zeros(
            n,
            self.hidden_dim,
        ).cuda()

        time_1 = 0
        time_2 = 0

        for i in range(self.n_layer):
            t_1 = time.time()

            nodes, edges, old_nodes_new_idx = self.loader.get_neighbors(
                nodes.data.cpu().numpy(),
                mode,
            )

            time_1 += time.time() - t_1

            t_2 = time.time()

            hidden = self.layers[i](
                q_sub,
                q_rel,
                hidden,
                edges,
                nodes.size(0),
                old_nodes_new_idx,
            )

            h0 = torch.zeros(
                1,
                nodes.size(0),
                hidden.size(1),
            ).cuda().index_copy_(
                1,
                old_nodes_new_idx,
                h0,
            )

            hidden = self.dropout(hidden)

            hidden, h0 = self.gru(
                hidden.unsqueeze(0),
                h0,
            )

            hidden = hidden.squeeze(0)

            if i < self.n_layer - 1:
                if self.increase:
                    hidden, bool_same_nodes = self.soft_to_hard(
                        i,
                        hidden,
                        nodes,
                        n_ent,
                        n,
                        old_nodes_new_idx,
                        q_rel,
                    )
                else:
                    raise RuntimeError("increase=False is not supported.")

                nodes = nodes[bool_same_nodes]
                hidden = hidden[bool_same_nodes]
                h0 = h0[:, bool_same_nodes]

            time_2 += time.time() - t_2

        self.time_1 = time_1
        self.time_2 = time_2

        base_score = self.W_final(hidden).squeeze(-1)

        # 只在 NELL 上加轻量关系感知最终打分
        if self.is_nell:
            q_rel_emb = self.layers[-1].rela_embed(q_rel)
            node_q_rel = q_rel_emb[nodes[:, 0]]

            rel_input = torch.cat(
                [
                    hidden,
                    node_q_rel,
                    hidden * node_q_rel,
                ],
                dim=-1,
            )

            rel_score = self.W_rel_final(rel_input).squeeze(-1)

            # 轻量融合：保持原分数为主，关系分数只负责把正确答案推进前 10
            scores = 0.8 * base_score + 0.2 * rel_score
        else:
            scores = base_score

        scores_all = torch.zeros(
            (n, n_ent)
        ).cuda()

        scores_all[
            [nodes[:, 0], nodes[:, 1]]
        ] = scores

        return scores_all


class GNN_induc(GNNModel):
    def __init__(self, params, loader):
        super(GNN_induc, self).__init__(params, loader)