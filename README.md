# Language model pretraining dynamics

How much of a model’s training outcome can we predict before training starts? Can an inexpensive auxiliary model help steer optimization? These small Transformer experiments study both questions under fixed training budgets.

## Forecasting the best observed validation loss

The target is the lowest average validation NLL across 20 evaluations along a 320-step AdamW trajectory. Each evaluation used 64 windows. We used 96 trajectories for fitting and 128 for evaluation across eight new corpora.

| Pretraining information | MAE, nats/token | R² |
|---|---:|---:|
| Architecture and data configuration | 0.03541 | 0.9652 |
| Configuration plus training and validation text statistics | 0.03222 | 0.9703 |
| Same features plus initial weight statistics | 0.03341 | 0.9649 |

Differences between configurations were predictable. Within the same configuration the last predictor ranked just 28 of 64 pairs of initializations correctly. The target uses validation data for checkpoint selection and measures the best observed point on one path.

[Individual predictions](forecast/predictions.csv) · [Scoring code](forecast/pretrain_score.py) · [Training code](forecast/core.py)

![Validation loss predictions](forecast/NTP-Minimum.png)

## Gradients, growth and statistical structure

- [Auxiliary gradients](gradient/THEORY.md). The small model’s gradient retained information about the full gradient. An early advantage disappeared. The paired final test NLL of the keep variant exceeded the full-model baseline by 0.0110 nats/token over three seeds. See the [protocol](gradient/PROTOCOL.md) and [per-seed table](gradient/per_seed.csv).
- [Function-preserving growth](growth/grow.py). A four-layer Transformer expanded its feedforward layers using gradient information. The six-seed [comparison](growth/summary.csv) showed no clear advantage over matched expansion controls.
- [Learning curves by statistical order](NTP-各阶统计学习曲线.pdf) and the [underlying table](NTP-学习曲线.csv) track next-token gains at different context lengths.

The separate [predictive spectrum study](https://github.com/megaknight114/predictive-spectrum-scaling-private) examines the data operator. Access requires permission.

Each directory contains selected research code and results. Run individual scripts in their own subdirectory. The original corpora, machine-specific text preparation environment, per-run arrays and model checkpoints are omitted. These experiments do not establish scaling to large models.

## Check the archive

Recompute MAE and R² for all four predictors and the final loss difference for the auxiliary gradient study. Run from the repository root with Python 3.10 or later. The check uses the standard library and does not require a GPU.

```sh
python3 verify.py
```

The script checks the files listed in `SHA256SUMS` and the recorded measurements. Full training and independent proof review are outside the scope of this check.
