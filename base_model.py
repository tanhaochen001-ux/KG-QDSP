import time
import torch
import numpy as np
from tqdm import tqdm

from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from models import GNN_induc
from utils import cal_ranks, cal_performance


class BaseModel(object):
    def __init__(self, args, loader):
        self.model = GNN_induc(args, loader)
        self.model.cuda()

        self.loader = loader
        self.n_ent = loader.n_ent
        self.n_ent_ind = loader.n_ent_ind
        self.n_batch = args.n_batch

        self.n_train = loader.n_train
        self.n_valid = loader.n_valid
        self.n_test = loader.n_test
        self.n_layer = args.n_layer

        self.optimizer = Adam(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.lamb,
        )

        self.scheduler = ExponentialLR(
            self.optimizer,
            args.decay_rate,
        )

        self.t_time = 0

    def train_batch(self):
        epoch_loss = 0

        batch_size = self.n_batch
        n_batch = self.n_train // batch_size + (self.n_train % batch_size > 0)

        t_time = time.time()
        self.model.train()

        train_bar = tqdm(
            range(n_batch),
            desc="Train",
            ncols=100,
            leave=False,
        )

        for i in train_bar:
            start = i * batch_size
            end = min(self.n_train, (i + 1) * batch_size)
            batch_idx = np.arange(start, end)

            triple = self.loader.get_batch(batch_idx)

            self.model.zero_grad()

            scores = self.model(triple[:, 0], triple[:, 1])

            row_idx = torch.arange(len(scores)).cuda()
            col_idx = torch.LongTensor(triple[:, 2]).cuda()

            pos_scores = scores[row_idx, col_idx]

            max_n = torch.max(scores, 1, keepdim=True)[0]

            loss = torch.sum(
                -pos_scores
                + max_n.squeeze(1)
                + torch.log(torch.sum(torch.exp(scores - max_n), 1))
            )

            loss.backward()
            self.optimizer.step()

            # 避免 NaN
            for p in self.model.parameters():
                X = p.data.clone()
                flag = X != X
                X[flag] = np.random.random()
                p.data.copy_(X)

            epoch_loss += loss.item()

            train_bar.set_postfix(
                loss=f"{epoch_loss / (i + 1):.4f}"
            )

        self.scheduler.step()
        self.t_time += time.time() - t_time

        valid_mrr, test_mrr, out_str = self.evaluate()

        return valid_mrr, test_mrr, out_str

    def evaluate(self):
        batch_size = self.n_batch

        # =========================
        # Valid
        # =========================
        n_data = self.n_valid
        n_batch = n_data // batch_size + (n_data % batch_size > 0)

        ranking = []
        masks = []

        self.model.eval()
        i_time = time.time()

        valid_bar = tqdm(
            range(n_batch),
            desc="Valid",
            ncols=100,
            leave=False,
        )

        with torch.no_grad():
            for i in valid_bar:
                start = i * batch_size
                end = min(n_data, (i + 1) * batch_size)
                batch_idx = np.arange(start, end)

                subs, rels, objs = self.loader.get_batch(
                    batch_idx,
                    data="valid",
                )

                scores = self.model(subs, rels).data.cpu().numpy()

                filters = []

                for j in range(len(subs)):
                    filt = self.loader.val_filters[(subs[j], rels[j])]

                    filt_1hot = np.zeros((self.n_ent,))
                    filt_1hot[np.array(filt)] = 1

                    filters.append(filt_1hot)

                    # 每个真实答案都对应一个 mask
                    ans_num = int(np.sum(objs[j]))
                    candidate_num = self.n_ent - int(np.sum(filt_1hot)) + ans_num

                    for _ in range(ans_num):
                        masks.append(candidate_num)

                filters = np.array(filters)

                ranks = cal_ranks(scores, objs, filters)
                ranking += ranks

        ranking = np.array(ranking)
        masks = np.array(masks)

        v_mrr, v_mr, v_h1, v_h3, v_h10, v_h1050 = cal_performance(
            ranking,
            masks,
        )

        # =========================
        # Test
        # =========================
        n_data = self.n_test
        n_batch = n_data // batch_size + (n_data % batch_size > 0)

        ranking = []
        masks = []

        test_bar = tqdm(
            range(n_batch),
            desc="Test",
            ncols=100,
            leave=False,
        )

        with torch.no_grad():
            for i in test_bar:
                start = i * batch_size
                end = min(n_data, (i + 1) * batch_size)
                batch_idx = np.arange(start, end)

                subs, rels, objs = self.loader.get_batch(
                    batch_idx,
                    data="test",
                )

                scores = self.model(
                    subs,
                    rels,
                    "inductive",
                ).data.cpu().numpy()

                filters = []

                for j in range(len(subs)):
                    filt = self.loader.tst_filters[(subs[j], rels[j])]

                    filt_1hot = np.zeros((self.n_ent_ind,))
                    filt_1hot[np.array(filt)] = 1

                    filters.append(filt_1hot)

                    ans_num = int(np.sum(objs[j]))
                    candidate_num = self.n_ent_ind - int(np.sum(filt_1hot)) + ans_num

                    for _ in range(ans_num):
                        masks.append(candidate_num)

                filters = np.array(filters)

                ranks = cal_ranks(scores, objs, filters)
                ranking += ranks

        ranking = np.array(ranking)
        masks = np.array(masks)

        t_mrr, t_mr, t_h1, t_h3, t_h10, t_h1050 = cal_performance(
            ranking,
            masks,
        )

        i_time = time.time() - i_time

        out_str = (
            "%.4f %.4f %.4f    "
            "%.4f %.1f %.4f %.4f %.4f %.4f         "
            "%.4f %.1f %.4f %.4f %.4f %.4f"
            % (
                self.model.time_1,
                self.model.time_2,
                i_time,
                v_mrr,
                v_mr,
                v_h1,
                v_h3,
                v_h10,
                v_h1050,
                t_mrr,
                t_mr,
                t_h1,
                t_h3,
                t_h10,
                t_h1050,
            )
        )

        return v_mrr, t_mrr, out_str