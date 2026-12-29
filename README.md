# Causal Adversarial Training

Research code for causal adversarial training on GLUE and AdvGLUE sequence classification tasks: SST-2, QQP, QNLI, MNLI, and RTE.

## Installation

Use Python 3.10 or 3.11 in a fresh environment. Install a PyTorch build appropriate for your CUDA installation first, then:

```bash
python -m pip install -r requirements.txt
```

The scripts download pretrained models, GLUE, AdvGLUE, and the accuracy metric from Hugging Face using the `datasets` and `evaluate` interfaces.

## Train and evaluate

Run commands from the repository root. A CUDA GPU and sufficient disk space for checkpoints are recommended. By default the scripts train, select the checkpoint with the best clean validation accuracy, and evaluate on clean GLUE and AdvGLUE validation splits. MNLI uses GLUE validation_matched.

```bash
python train_causal.py \
  --model_name microsoft/deberta-v3-base --task_name sst2 \
  --batch_size 8 --grad_accum 4 --epochs 3 --seed 42 \
  --max_length 128 --regularizer_mode causal_te_nde \
  --results_dir results/causal
```

Matched style-consistency and no-regularizer controls:

```bash
python train_causal.py --model_name microsoft/deberta-v3-base --task_name sst2 --batch_size 8 --grad_accum 4 --epochs 3 --seed 42 --regularizer_mode style_consistency --style_consistency_metric kl --results_dir results/style_kl
python train_causal.py --model_name microsoft/deberta-v3-base --task_name sst2 --batch_size 8 --grad_accum 4 --epochs 3 --seed 42 --regularizer_mode none --results_dir results/no_regularizer
```

`none` retains the same perturbation-generation computation and removes its auxiliary loss; it is **not** a plain vanilla training baseline. These controls share the perturbation-generation procedure and budget, not guaranteed numerically identical trajectories across separately trained models.

Baseline implementations:

```bash
python train_smart.py --model_name microsoft/deberta-v3-base --task_name sst2 --batch_size 8 --grad_accum 4 --epochs 3 --seed 42
python train_freelbpp.py --model_name microsoft/deberta-v3-base --task_name sst2 --batch_size 8 --grad_accum 4 --epochs 3 --seed 42
```

Both baseline scripts use maximum sequence length 128. They save JSON to `smart_experiment_results/` and `freelbpp_experiment_results/`. The causal script uses `--results_dir`. Causal and SMART checkpoints default to `saved_models/`; FreeLB++ checkpoints default to `saved_models_freelbpp/`.

For seeds 13, 42, and 87, repeat the same command with only `--seed` changed. Summarize one causal/control result directory with:

```bash
python summarize_results.py --results_dir results/causal --output_csv results/causal/summary.csv
```

## Implemented objective

Let z_clean, z_adv, and z_style denote class logits. The default branch computes TE = z_clean - z_adv and NDE = z_style - z_adv, then:

```text
p_TE = softmax(TE, dim=-1)
p_NDE = softmax(NDE, dim=-1)
loss = cross_entropy(z_clean, labels) + lambda_reg * KL(p_TE || p_NDE)
```

Softmax is applied to each effect vector over the class dimension, with temperature 1. KL is summed over classes and averaged over the batch (`batchmean`). Both effect vectors remain differentiable.

For `style_consistency --style_consistency_metric kl`, the auxiliary loss is KL(softmax(stop_gradient(z_clean)) || softmax(z_style)), with temperature 1 and batchmean reduction. `sym_kl` and `mse` are also supported; see the implementation for their gradient treatment.

## Configuration

The causal script uses learning rate 2e-5, weight decay 0.01, adversarial radius 0.03, sign-update step size 0.01, and one adversarial search step. Style search uses radius 0.01, step size 0.01, two steps, orthogonality weight 1.0, and attraction weight 0.0. SST-2 instead uses style radius 0.025, three steps, orthogonality weight 0.1, and attraction weight 0.18. `lambda_reg` defaults to 1.0.

## Files

- `train_causal.py`: causal and matched-control training.
- `train_smart.py`: SMART baseline training.
- `train_freelbpp.py`: local FreeLB++ baseline training.
- `summarize_results.py`: convert saved causal/control JSON summaries to CSV.
- `scripts/check_release.py`: offline syntax and release-content checks.

## Offline checks

Run `python scripts/check_release.py` to check Python syntax and detect prohibited release artifacts.
