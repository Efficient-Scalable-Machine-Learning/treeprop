# TreeProp

Official implementation of **Breaking Chains with Trees: Model-Parallel Deep Learning with O(log N) Time Complexity** (AAAI 2027).

[Paper (arXiv)](https://arxiv.org/abs/2606.21497)

TreeProp is a tree-structured approach to training deep neural networks with logarithmic critical-path depth, assuming sufficient parallel resources. It also allows multiple inference paths within a single trained network.

This repository contains TreeProp and backpropagation (BP) implementations for sigmoid networks and Vision Transformers.

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing the results

To reproduce the classification experiments in the paper, try the configurations below. We use three seeds (1, 2 and 3) and report the mean and standard deviation.

### Vision Transformers

The following are the selected configurations for the seven-block Vision Transformers.

#### CIFAR-10

```bash
for seed in 1 2 3; do
    python treeprop_vit_training.py --data cifar10 \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.0005 --weight_decay 0.05 --dropout 0.1 \
        --randaug --use_noise --noise_std 0.005 --noise_schedule depthwise \
        --scale_u_left 1.0 --scale_u_right 0.0 --topk 1 --seed "$seed"
done
```

#### CIFAR-100

```bash
for seed in 1 2 3; do
    python treeprop_vit_training.py --data cifar100 \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.0005 --weight_decay 0.05 --dropout 0.1 \
        --randaug --use_noise --noise_std 0.002 --noise_schedule depthwise \
        --scale_u_left 1.0 --scale_u_right 0.0 --topk 1 --seed "$seed"
done
```

#### TinyImageNet

```bash
for seed in 1 2 3; do
    python treeprop_vit_training.py --data tiny_imagenet \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.0005 --weight_decay 0.05 --dropout 0.1 \
        --randaug --use_noise --noise_std 0.005 --noise_schedule depthwise \
        --scale_u_left 1.0 --scale_u_right 0.0 --topk 1 --seed "$seed"
done
```

#### Backpropagation baselines

```bash
for seed in 1 2 3; do
    python bp_vit_training.py --data cifar10 \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.001 --weight_decay 0.05 --dropout 0.1 \
        --randaug --topk 1 --seed "$seed"

    python bp_vit_training.py --data cifar100 \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.0005 --weight_decay 0.05 --dropout 0.0 \
        --randaug --topk 1 --seed "$seed"

    python bp_vit_training.py --data tiny_imagenet \
        --epochs 500 --batch_size 512 --num_transformer_layers 7 \
        --E 240 --H 6 --lr 0.0005 --weight_decay 0.05 --dropout 0.1 \
        --randaug --topk 1 --seed "$seed"
done
```

The scripts select the best checkpoint using validation accuracy and report its test accuracy. TreeProp additionally reports the accuracy of the available inference paths. To train shorter BP baselines, change `--num_transformer_layers` to the desired depth.

## Ablations

To try loss ablations:

- `--train_depth0_ce_only`: retain cross-entropy losses only at depth zero.
- `--train_depth0_kl_only`: retain hidden-node KL losses only at depth zero.
- `--discard_all_kl_loss`: exclude hidden-node KL losses from the optimization objective while retaining the feedback computation.

### MNIST: sigmoid feedforward networks

The MNIST experiments use AdamW, batch size 64, learning rate 0.001, weight decay 0.01 and 100 epochs. The evaluated tree depths are 2, 3 and 4, corresponding to 4, 8 and 16 sequential layers including the classifier. Hidden dimensions are 50, 100 and 500.

The following commands run the corresponding architecture sweep using the released sigmoid implementation. The BP argument `--num_layers` counts hidden layers only (excluding the classifier).

```bash
for seed in 1 2 3; do
    for depth in 2 3 4; do
        for hidden in 50 100 500; do
            python treeprop_mnist_training.py \
                --epochs 100 --batch_size 64 --lr 0.001 --weight_decay 0.01 \
                --depth "$depth" --hidden_size "$hidden" \
                --gaussian_temp 0.0 --feedback_scale 0.001 --seed "$seed"

            python bp_mnist_training.py \
                --epochs 100 --batch_size 64 --lr 0.001 --weight_decay 0.01 \
                --num_layers "$((2**depth - 1))" --hidden_units "$hidden" \
                --seed "$seed"
        done
    done
done
```

### Sequential and permuted sequential MNIST (TreeProp-TT)

For recurrent sequence modeling, we evaluate TreeProp-TT using GRU
and Elman cells on sequential MNIST (sMNIST) and permuted sequential
MNIST (psMNIST).

We use a hidden size of 2048, batch size of 128, learning rate of
0.001, weight decay of 0.0001 and 200 training epochs.

#### TreeProp-TT

```bash
for seed in 1 2 3; do
    for depth in 6 8; do
        for cell in gru_manual ff; do
            python treeprop_tt.py \
                --depth "$depth" --cell "$cell" \
                --hidden_size 2048 --epochs 200 \
                --batch_size 128 --lr 0.001 \
                --bf16 --hbll_only --seed "$seed"
        done
    done
done
```

For permuted sequential MNIST, additionally specify:

```bash
--permute --perm_seed 1234
```

For TreeProp-TT with four consistency iterations (K = 4), add:

```bash
--cc_weight 1.0 --cc_iters 4
```

We use K = 4 for the GRU experiment on psMNIST at depth 8
and K = 0 for the other reported main-text TreeProp-TT configurations.

#### Backpropagation through time (BPTT)

```bash
for seed in 1 2 3; do
    for depth in 6 8; do
        for cell in gru_manual ff; do
            python treeprop_tt.py \
                --depth "$depth" --cell "$cell" \
                --hidden_size 2048 --epochs 200 \
                --batch_size 128 --lr 0.001 \
                --bf16 --baseline_only --base_patience 20 \
                --seed "$seed"
        done
    done
done
```

The sequence length is determined by the tree depth as N = 2^D.
The scripts report both validation-selected test accuracy (`VALSEL`)
and maximum observed test accuracy (`TESTMAX`).

For the main-text results, use the validation-selected test accuracy
of the sequentially deployed model.

## Optional experiment logging

To enable Weights & Biases logging for the ViT and sigmoid
feedforward MNIST experiments, append:

```bash
--wandb --wandb_project treeprop
```

## Acknowledgements

Our Vision Transformer backbone is based on the
[Contrastive Forward-Forward (CFF+M)](https://github.com/HosseinAghagol/ContrastiveFF)
implementation by Aghagolzadeh and Ezoji (2025).

For the CFF+M baseline, please refer to their original repository.

## Citation

If you use TreeProp in your research, please cite:

```bibtex
@misc{sushma2026breakingchainstreesmodelparallel,
    title={Breaking Chains with Trees: Model-Parallel Deep Learning with $\mathcal{O}(\log N)$ Time Complexity},
    author={Neeraj Mohan Sushma and Aditya Nagarsekar and Cabrel Teguemne Fokam and Robin Schiewer and Amit Kumar Pal and Anand Subramoney and David Kappel},
    year={2026},
    eprint={2606.21497},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2606.21497}
}
```