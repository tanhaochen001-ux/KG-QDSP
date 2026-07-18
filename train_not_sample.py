import argparse
import random
from pathlib import Path

import numpy as np
import torch

from adgnn import ADGNN, InductiveDataset
from adgnn.trainer import Trainer


def main():
    p = argparse.ArgumentParser(description="Train ADGNN for inductive KG completion")
    p.add_argument("--data", required=True, help="Base dataset directory; DIR_ind must also exist")
    p.add_argument("--output", default="outputs/run")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--fanout", type=int, default=64, help="neighbors/layer; 0 keeps all")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--negatives", type=int, default=32)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    data = InductiveDataset(args.data)
    model = ADGNN(data, args.hidden_dim, args.layers, args.dropout, args.fanout).to(args.device)
    trainer = Trainer(model, data, lr=args.lr, negatives=args.negatives)
    result = trainer.fit(
        args.epochs,
        args.batch_size,
        Path(args.output),
        args.patience,
        args.eval_every,
    )
    print("test:", result)


if __name__ == "__main__":
    main()