# Inductive KG Completion

This is the integrated inductive version. The original `sample` and `not_sample` folders have been flattened into one directory.

## Files

- `train.py`: unified entrance.
- `train_sample.py`: sampled branch, used by WN18RR by default.
- `train_not_sample.py`: not-sampled relation-aware branch, used by FB15k-237 and NELL-995 by default.
- `base_model.py`, `load_data.py`, `models.py`, `utils.py`: sampled branch implementation.
- `adgnn/`: not-sampled relation-aware branch implementation.
- `data/`: inductive datasets.

## Run

Auto mode:

```powershell
python train.py --data WN18RR_v1
python train.py --data fb237_v1
python train.py --data nell_v1
```

Auto mode uses:

```text
WN18RR -> train_sample.py
FB237/NELL -> train_not_sample.py
```

Force a branch:

```powershell
python train.py --mode sample --data WN18RR_v1
python train.py --mode not_sample --data fb237_v1 --epochs 100 --eval-every 5
```

You can also pass dataset paths:

```powershell
python train.py --data data/WN18RR_v1
python train.py --data data/fb237_v1
```

Outputs are saved under `outputs/` by default and are ignored by Git.
