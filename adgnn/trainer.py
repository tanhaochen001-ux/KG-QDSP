from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm


def metrics(ranks):
    x = torch.as_tensor(ranks, dtype=torch.float)
    return {
        "mrr": (1 / x).mean().item(),
        **{f"hits@{k}": (x <= k).float().mean().item() for k in (1, 3, 10)},
    }


class Trainer:
    def __init__(self, model, dataset, lr=3e-4, weight_decay=1e-6, negatives=64,
                 margin_min=0.5, margin_max=1.0, adversarial_temperature=1.0):
        self.model, self.data = model, dataset
        self.device = next(model.parameters()).device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.negatives = negatives
        self.margin_min, self.margin_max = margin_min, margin_max
        self.temperature = adversarial_temperature

        # 检测WN18RR
        data_name = str(getattr(self.data, "root", "")).lower()
        self.is_wn18rr = "wn18rr" in data_name
        if self.is_wn18rr:
            print(f"WN18RR detected: using specialized training strategy")

    def train_epoch(self, batch_size: int, epoch: int, epochs: int):
        self.model.train()
        triples = self.data.train_queries[np.random.permutation(len(self.data.train_queries))]
        curriculum = epoch / max(epochs - 1, 1)

        data_name = str(getattr(self.data, "root", "")).lower()

        # WN18RR的温和优化策略
        if self.is_wn18rr:
            schedule = min(curriculum / 0.5, 1.0)

            # WN18RR 层级结构强，困难负样本不要太激进
            hard_fraction = 0.05 + 0.25 * schedule
            margin = 0.35 + 0.25 * schedule

            current_temp = self.temperature
        elif "fb237" in data_name:
            schedule = min(curriculum / 0.35, 1.0)
            hard_fraction = 0.2 + 0.18 * schedule
            margin = 0.5 + 0.12 * schedule
            current_temp = self.temperature
        else:
            hard_fraction = 0.2 + 0.8 * curriculum
            margin = self.margin_min + (self.margin_max - self.margin_min) * curriculum
            current_temp = self.temperature

        losses, reachable_count, example_count = [], 0, 0

        batches = range(0, len(triples), batch_size)
        bar = tqdm(
            batches,
            total=(len(triples) + batch_size - 1) // batch_size,
            desc=f"Epoch {epoch + 1}/{epochs} [train]",
            unit="batch",
            leave=False,
        )
        for start in bar:
            batch = torch.as_tensor(triples[start:start + batch_size], device=self.device)

            # Always remove the answer edge and its inverse. This prevents label
            # leakage and forces the model to learn transferable relation paths.
            warmup_epochs = max(3, int(0.2 * epochs))

            if self.is_wn18rr:
                scores = self.model(
                    self.data.train_graph, batch[:, 0], batch[:, 1], batch[:, 2]
                )
            else:
                scores = self.model(
                    self.data.train_graph, batch[:, 0], batch[:, 1], batch[:, 2]
                )
            pos = scores.gather(1, batch[:, 2, None]).squeeze(1)
            reachable = pos > -1e8
            reachable_count += int(reachable.sum())
            example_count += len(batch)
            if not reachable.any():
                continue

            scores = scores[reachable]
            pos = pos[reachable]
            targets = batch[reachable, 2]
            masked = scores.clone()
            masked.scatter_(1, targets[:, None], -1e9)

            # Curriculum hard negatives
            hard_k = max(1, round(self.negatives * hard_fraction))
            hard_k = min(hard_k, max(1, masked.size(1) - 1))
            hard = masked.topk(hard_k, dim=1).values
            random_k = self.negatives - hard_k
            if random_k > 0:
                random_index = torch.randint(
                    masked.size(1), (len(masked), random_k), device=self.device
                )
                negative = torch.cat((hard, masked.gather(1, random_index)), dim=1)
            else:
                negative = hard

            valid_negative = negative > -1e8
            logits = (negative - pos[:, None] + margin) / current_temp
            weights = torch.softmax(
                negative.detach().masked_fill(~valid_negative, -1e9) / current_temp,
                dim=1,
            )
            per_negative = F.softplus(logits) * valid_negative
            loss = (weights * per_negative).sum(dim=1).mean()

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(loss.item())
            coverage = reachable_count / max(example_count, 1)
            bar.set_postfix(loss=f"{np.mean(losses):.4f}", coverage=f"{coverage:.1%}")

        coverage = reachable_count / max(example_count, 1)
        return float(np.mean(losses)) if losses else 0.0, margin, hard_fraction, coverage

    @torch.no_grad()
    def evaluate(self, split="valid", batch_size=32):
        self.model.eval()
        queries = getattr(self.data, f"{split}_queries")
        ranks = []
        batches = range(0, len(queries), batch_size)
        bar = tqdm(
            batches,
            total=(len(queries) + batch_size - 1) // batch_size,
            desc=f"Evaluating {split}",
            unit="batch",
            leave=False,
        )
        for start in bar:
            batch = torch.as_tensor(queries[start:start + batch_size], device=self.device)
            scores = self.model(self.data.ind_graph, batch[:, 0], batch[:, 1])
            for row, (head, relation, tail) in zip(scores, batch.tolist()):
                filtered = self.data.filters[(head, relation)] - {tail}
                if filtered:
                    row[list(filtered)] = -1e9
                target_score = row[tail].item()
                if target_score <= -1e8:
                    rank = self.data.ind_graph.num_entities - len(filtered)
                else:
                    rank = int((row > target_score).sum().item()) + 1
                ranks.append(rank)
        return metrics(ranks)

    def fit(self, epochs, batch_size, output: Path, patience=40, eval_every=5):
        output.mkdir(parents=True, exist_ok=True)
        best, stale, history = -1.0, 0, []
        for epoch in range(epochs):
            loss, margin, hard, coverage = self.train_epoch(batch_size, epoch, epochs)
            should_evaluate = (
                    epoch == 0 or (epoch + 1) % eval_every == 0 or epoch + 1 == epochs
            )
            if not should_evaluate:
                row = {
                    "epoch": epoch + 1,
                    "loss": loss,
                    "margin": margin,
                    "hard_fraction": hard,
                    "train_reachable": coverage,
                }
                history.append(row)
                tqdm.write(json.dumps(row))
                continue
            valid = self.evaluate("valid", batch_size)
            row = {
                "epoch": epoch + 1,
                "loss": loss,
                "margin": margin,
                "hard_fraction": hard,
                "train_reachable": coverage,
                **valid,
            }
            history.append(row)
            tqdm.write(json.dumps(row))
            if valid["hits@10"] > best:
                best, stale = valid["hits@10"], 0
                torch.save(
                    {"model": self.model.state_dict(), "epoch": epoch + 1, "valid": valid},
                    output / "best.pt",
                )
            else:
                stale += 1
                if stale >= patience:
                    break

        (output / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        state = torch.load(output / "best.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        test = self.evaluate("test", batch_size)
        (output / "test_metrics.json").write_text(
            json.dumps(test, indent=2), encoding="utf-8"
        )
        return test