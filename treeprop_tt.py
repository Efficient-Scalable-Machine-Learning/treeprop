"""TreeProp-TT on sequential / permuted sequential MNIST: tree-trained recurrent cell vs. a matched BPTT baseline.

Task
----
The 784 pixels of an image are read as N = 2^D steps of `cols = ceil(784 / N)` pixels each (zero-padded at the
start if 784 is not divisible by N). The deployed model is one recurrent cell rolled over the N steps,
    h_n = f_0(h_{n-1}, x_{n-1}),   n = 1..N,   h_0 = 0,   with input steps x_0 .. x_{N-1},
followed by a linear readout of h_N.

Training (TreeProp-TT)
----------------------
Positions 0..N of the chain are arranged in a binary tree. Position n (0 < n < N) sits at tree depth
d(n) = number of trailing zero bits of n, with left parent n - 2^d and right parent n + 2^d. Depth 0 holds the
odd positions; depth D-1 holds the root N/2. Each depth d owns ONE cell f_d (which reads 2^d steps of input at
once) and one linear readout. A node at position n and depth d computes

    state       h_n      = f_d(h_{n - 2^d}, x_{n-2^d .. n-1})      from the left parent's state
    prediction  hhat     = f_d(h_n,         x_{n .. n+2^d-1})    of the right parent's state h_{n + 2^d}

and is trained by a local loss on the prediction:
  * right parent is position N (one node per depth): cross-entropy of readout_d(hhat) with the label;
  * otherwise: mean squared error between hhat and the right parent's state.
States passed between nodes and loss targets are detached, so no gradient crosses a node. All nodes of a depth
are evaluated in one batched call, which makes the training span O(log N).

Consistency sweeps (optional, --cc_weight > 0)
----------------------------------------------
The depth-0 cell is additionally trained on its own outputs. Depth-0 nodes come in pairs of positions
(2k-1, 2k). Starting from the predictions of the tree pass, each sweep recomputes every pair from the previous
pair's state of the preceding sweep; all pairs run in parallel. After `--cc_iters` sweeps the states are matched
to the tree's states (mean squared error), and the final position is scored with the depth-0 readout
(cross-entropy). Only the last sweep is differentiated.

Baseline
--------
The same cell rolled over the N steps and trained with backpropagation through time, with early stopping on
validation accuracy.

Reproducing the paper's results
-------------------------------
Every run uses hidden size 2048, 200 epochs, batch size 128 and learning rate 1e-3. MNIST must be in ./data
(it is downloaded on first use). One command is one run on one GPU:

    COMMON="--hidden_size 2048 --epochs 200 --batch_size 128 --lr 1e-3"
    PS="--permute --perm_seed 1234"                      # add for permuted MNIST
    K4="--cc_weight 1.0 --cc_iters 4"                    # add for K = 4 (leave out for K = 0)

    # TreeProp-TT, GRU (use --cell ff for the Elman cell), depth D, seed S
    python treeprop_tt.py $COMMON --bf16 --seed S --depth D --cell gru_manual --treeprop_only [$K4] [$PS]
    # BPTT baseline with the same cell
    python treeprop_tt.py $COMMON [--bf16] --seed S --depth D --cell gru_manual --baseline_only --base_patience 20 [$PS]

What to read from the last line of the output (it starts with FINAL):
    "VALSEL seq0 val a% -> test b%"   b = test accuracy of the deployed cell at the best validation evaluation
    "TESTMAX best_seq0 c%"            c = best test accuracy of the deployed cell over all evaluations
    "TESTMAX ... best_tree e%"        e = best test accuracy of a tree readout over all evaluations and depths
    "BASELINE VALSEL val a% -> test b%" and "TESTMAX c%"   the same two numbers for the baseline

1. Main-text table (D = 6 and D = 8; mean and spread over three seeds; value b, with --bf16):

       MNIST   GRU    D=6:  --depth 6 --cell gru_manual --treeprop_only
       MNIST   Elman  D=6:  --depth 6 --cell ff         --treeprop_only
       psMNIST GRU    D=6:  --depth 6 --cell gru_manual --treeprop_only $PS
       psMNIST Elman  D=6:  --depth 6 --cell ff         --treeprop_only $PS
       MNIST   GRU    D=8:  --depth 8 --cell gru_manual --treeprop_only
       MNIST   Elman  D=8:  --depth 8 --cell ff         --treeprop_only
       psMNIST GRU    D=8:  --depth 8 --cell gru_manual --treeprop_only $K4 $PS
       BPTT column:         the same --depth / --cell / $PS with --baseline_only --base_patience 20

   The three seeds used for the paper, and whether its baselines ran with --bf16, are not recorded.

2. Appendix table over depths (GRU: D = 1..8, Elman: D = 1..6, both datasets; single run, --seed 0):

       TreeProp-TT, GRU:    --depth D --cell gru_manual --treeprop_only        (K = 0)
                            --depth D --cell gru_manual --treeprop_only $K4    (K = 4)
                            (the table lists the smallest K whose value c is within 0.1 points of the best)
       TreeProp-TT, Elman:  --depth D --cell ff --treeprop_only                (K = 0)
       BPTT:                --depth D --cell <cell> --baseline_only --base_patience 20, WITHOUT --bf16

   The table reports value c (deployed cell), value e (tree) and the baseline's TESTMAX. The paper's appendix
   runs trained on all 60,000 images; this file holds out 5,000 of them for validation, so those numbers are
   reproduced only approximately.

3. Appendix ablations (GRU, --seed 0, value c):

       K = 0 against K = 4, D = 1..10, both datasets:   as in 2, also for --depth 9 and --depth 10
       number of iterations, permuted MNIST, D = 9, 10: --treeprop_only --cc_weight 1.0 --cc_iters 6 $PS   (and 8)
       consistency weight, MNIST, D = 8, 9:             --treeprop_only --cc_weight 0.5 --cc_iters 4       (and 2.0)

4. Speed-up figure (GRU, MNIST, D = 1..8). Separate 12-epoch timing runs, one after the other on a node that
   runs nothing else (see `jobs/h2048_time.sh`):

       python treeprop_tt.py --hidden_size 2048 --epochs 12 --batch_size 128 --lr 1e-3 --seed 0 --bf16 \
           --depth D --cell gru_manual --treeprop_only $K4                          # TreeProp-TT, K = 4
       python treeprop_tt.py --hidden_size 2048 --epochs 12 --batch_size 128 --lr 1e-3 --seed 0 --bf16 \
           --depth D --cell gru_manual --treeprop_only                              # TreeProp-TT, K = 0
       python treeprop_tt.py --hidden_size 2048 --epochs 12 --batch_size 128 --lr 1e-3 --seed 0 --bf16 \
           --depth D --cell gru_manual --baseline_only --base_patience 999      # BPTT, never stopped early

   The plotted speed-up at depth D is (baseline time) / (TreeProp-TT time), where
     * the time of a run is the "avg_ep" printed on its "Ep 010" line: the mean time of the training loop over
       epochs 2 to 10 (the first epoch is left out, evaluation is not timed);
     * TreeProp-TT's time is taken from the K = 0 run if the appendix table lists K = 0 for that depth, and from
       the K = 4 run if it lists K = 4.
   The figure is drawn from these logs by `plot_percell3.py`; the accuracies printed under its points come from
   the 200-epoch runs of 2, not from the timing runs.
   Times from runs that share a GPU with other jobs are not comparable.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

VAL_SIZE = 5000      # images held out of the 60k training set for epoch / path selection
SPLIT_SEED = 4242    # fixed split, identical across runs, methods and --seed values
N_PIXELS = 784
N_CLASSES = 10


# =====================================================================================================================
# Recurrent cells. Both have the signature cell(x, h) -> new h.
# =====================================================================================================================

class GRUCell(nn.Module):
    """GRU written with explicit matrix products (PyTorch's gate convention), not the fused library kernel, so
    that TreeProp-TT and the BPTT baseline run identical per-step code and their wall-clock times are comparable."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.x = nn.Linear(input_size, 3 * hidden_size)      # input  -> reset, update, candidate
        self.h = nn.Linear(hidden_size, 3 * hidden_size)     # hidden -> reset, update, candidate

    def forward(self, x, h):
        xr, xz, xn = self.x(x).chunk(3, dim=-1)
        hr, hz, hn = self.h(h).chunk(3, dim=-1)
        r = torch.sigmoid(xr + hr)
        z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * n + z * h


class ElmanCell(nn.Module):
    """Gateless cell: one linear layer on [h, x] followed by a sigmoid."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lin = nn.Linear(hidden_size + input_size, hidden_size)

    def forward(self, x, h):
        return torch.sigmoid(self.lin(torch.cat([h, x], dim=-1)))


CELLS = {"gru_manual": GRUCell, "ff": ElmanCell}


# =====================================================================================================================
# TreeProp-TT model
#
# The comments give the paper's equations (appendix "Recurrent Sequence Modeling") next to the lines that compute
# them, with
#   x_n        input step n, counted from 0: seq[:, n]; the step from position n-1 to position n reads x_{n-1}
#   hbar_n     the clean state of the tree pass at position n: state[n]
#   htilde(i)  a state after correction iteration i (one pass of the `sweep` loop)
# In these comments n is a position. The local variable `n` in the code is the number of nodes in a batch.
# =====================================================================================================================

class TreeLevel(nn.Module):
    """Everything one tree depth owns: its cell f_d and its linear readout.

    The cell is used for both steps of a node (state from the left input block, prediction from the right one).
    """

    def __init__(self, cell_cls, input_size, hidden_size):
        super().__init__()
        self.cell = cell_cls(input_size, hidden_size)
        # A second cell is built and discarded on purpose: it draws random numbers, which keeps the initial
        # weights for a given --seed the same as in the published runs.
        cell_cls(input_size, hidden_size)
        self.readout = nn.Linear(hidden_size, N_CLASSES)


class NodeGroup(nn.Module):
    """Index tensors of a set of nodes that are evaluated together in one batched cell call.

    Each keyword argument becomes an integer tensor attribute that follows the model to its device. Position
    indices refer to chain positions 0..N; `left_steps` / `right_steps` are 0-based indices of the input steps a
    node reads.
    """

    def __init__(self, depth, is_output, **index_lists):
        super().__init__()
        self.depth = depth              # tree depth of the nodes (which TreeLevel they use)
        self.is_output = is_output      # True if the nodes' right parent is the output position N
        for name, values in index_lists.items():
            self.register_buffer(name, torch.tensor(values), persistent=False)

    def __len__(self):
        return self.node.numel()


class TreePropTT(nn.Module):
    """The training tree over N = 2^depth steps plus the deployed depth-0 chain.

    forward(x, labels)  -> (readout logits per depth, list of loss terms); the training loss is their sum.
    deployed(x)         -> logits of the depth-0 cell rolled step by step (the model used at inference).
    """

    def __init__(self, depth, hidden_size, cols, cell, cc_weight=0.0, cc_iters=1):
        super().__init__()
        self.depth = depth
        self.num_steps = 2 ** depth
        self.hidden_size = hidden_size
        self.cols = cols                # input features per step
        self.cc_weight = cc_weight      # weight of the consistency terms (0 = tree only)
        self.cc_iters = cc_iters        # number of consistency sweeps K
        # levels[d] holds the cell and readout of depth d; a depth-d cell reads 2^d steps (2^d * cols features).
        self.levels = nn.ModuleList(TreeLevel(CELLS[cell], (2 ** d) * cols, hidden_size) for d in range(depth))
        self.tree_groups = nn.ModuleList(self._tree_groups())
        self.chain_groups = nn.ModuleList(self._chain_groups())

    # ---- static structure -------------------------------------------------------------------------------------

    def _tree_groups(self):
        """Batches of the tree pass, in evaluation order: root depth first, and within a depth the node next to
        the output before the interior nodes. Parents are always at a larger depth, so they are ready in time."""
        N = self.num_steps
        groups = []
        for d in range(self.depth - 1, -1, -1):
            span = 2 ** d
            nodes = [n for n in range(1, N) if n % (2 * span) == span]      # positions n with d(n) = d
            output_nodes = [n for n in nodes if n + span == N]
            interior_nodes = [n for n in nodes if n + span != N]
            assert len(output_nodes) == 1
            for members, is_output in ((output_nodes, True), (interior_nodes, False)):
                if members:
                    groups.append(NodeGroup(
                        d, is_output,
                        node=members,                                                 # n
                        left_parent=[n - span for n in members],                      # n - 2^d
                        right_parent=[n + span for n in members],                     # n + 2^d
                        left_steps=[list(range(n - span, n)) for n in members],       # x_{n-2^d .. n-1}
                        right_steps=[list(range(n, n + span)) for n in members]))     # x_{n .. n+2^d-1}
        return groups

    def _chain_groups(self):
        """Batches of the consistency sweeps over the depth-0 chain. Pair k covers positions (2k-1, 2k); the last
        pair ends at the output position N and forms its own batch."""
        num_pairs = self.num_steps // 2
        pairs = list(range(1, num_pairs + 1))
        groups = []
        for members, is_output in (([k for k in pairs if k < num_pairs], False), ([num_pairs], True)):
            if members:
                groups.append(NodeGroup(
                    0, is_output,
                    # Pair k is the depth-0 node at the odd position n-1, with n = 2k.
                    node=[2 * k - 1 for k in members],                                # n-1
                    previous_node=[2 * k - 3 if k >= 2 else 0 for k in members],      # row of htilde_{n-2} (0 = h_0)
                    even_position=[2 * k for k in members],                           # n
                    left_steps=[[2 * k - 2] for k in members],                        # x_{n-2}
                    right_steps=[[2 * k - 1] for k in members]))                      # x_{n-1}
        return groups

    @staticmethod
    def _gather(seq, steps, batch_size):
        """Input blocks of a batch of nodes: seq [B, N, cols], steps [nodes, width] -> [nodes * B, width * cols]."""
        return seq[:, steps, :].permute(1, 0, 2, 3).reshape(steps.size(0) * batch_size, -1)

    # ---- training forward -------------------------------------------------------------------------------------

    def forward(self, x, labels=None):
        """Tree pass. x: [B, N * cols]. Returns ({depth: logits of that depth's output node}, [loss terms]).
        Without labels only the logits are computed (evaluation)."""
        B, N, H = x.size(0), self.num_steps, self.hidden_size
        seq = x.view(B, N, self.cols)
        # Per-position buffers, index 0..N. They hold detached values only: this is what makes training
        # block-local. Row 0 stays zero and is the start state h_0.
        state = torch.zeros(N + 1, B, H, device=x.device, dtype=x.dtype)        # hbar_n
        prediction = torch.zeros(N + 1, B, H, device=x.device, dtype=x.dtype)   # row n: node n's hhat of h_{n+2^d}

        logits_per_depth, losses = {}, []
        for group in self.tree_groups:
            level = self.levels[group.depth]                                          # f_d and its readout
            n = len(group)
            h_parent = state[group.left_parent].reshape(n * B, H)                     # hbar_{n-2^d}
            # state:       h_n  = f_d(h_{n-2^d}, x_{n-2^d .. n-1})
            h = level.cell(self._gather(seq, group.left_steps, B), h_parent)
            # prediction:  hhat = f_d(h_n, x_{n .. n+2^d-1})    of the right parent's state h_{n+2^d}
            h_hat = level.cell(self._gather(seq, group.right_steps, B), h)
            # Store detached copies. The cast matters under bfloat16 autocast, where the cell outputs are bfloat16
            # and the buffers keep the input's dtype.
            state[group.node] = h.view(n, B, H).detach().to(state.dtype)
            prediction[group.node] = h_hat.view(n, B, H).detach().to(prediction.dtype)

            # loss of the prediction:  -log p(y | hhat)                    if the right parent is the output
            #                          (1/H) ||hhat - hbar_{n+2^d}||^2     otherwise
            if group.is_output:                                   # right parent = output: classify
                logits = level.readout(h_hat)
                logits_per_depth[group.depth] = logits.view(n, B, -1)[0]
                if labels is not None:
                    losses.append(F.cross_entropy(logits, labels.repeat(n), reduction="sum") / B)
            elif labels is not None:                              # right parent = interior node: match its state
                target = state[group.right_parent].reshape(n * B, H).detach()
                diff = (h_hat - target).view(n, B, H)
                losses.append((diff * diff).mean(dim=(1, 2)).sum())   # mean per node, summed over the nodes

        if self.cc_weight > 0 and labels is not None:
            losses.extend(self._consistency_losses(seq, labels, state, prediction))
        return logits_per_depth, losses

    def _consistency_losses(self, seq, labels, state, prediction):
        """K sweeps of the depth-0 cell over its own outputs.

        Sweep 1 feeds every pair the previous pair's prediction from the tree pass; each later sweep feeds it the
        previous pair's result from the sweep before. Pairs are independent within a sweep, so each sweep is one
        batched call per group. Only the last sweep is differentiated and contributes loss terms.
        """
        B, H, w = seq.size(0), self.hidden_size, self.cc_weight
        cell, readout = self.levels[0].cell, self.levels[0].readout       # f_0 and its readout
        K = max(1, self.cc_iters)                                         # K
        # The input blocks do not depend on the sweep: gather them once (left = x_{n-2}, right = x_{n-1}; n even).
        inputs = [(self._gather(seq, g.left_steps, B), self._gather(seq, g.right_steps, B)) for g in self.chain_groups]
        # Two scratch buffers used alternately for the states at even positions (indexed by the pair's odd position).
        scratch = (torch.zeros_like(prediction), torch.zeros_like(prediction))
        current = prediction                                      # htilde(0): the tree pass's predictions
        losses = []
        for sweep in range(K):                                    # correction iteration i = sweep + 1
            last_sweep = sweep == K - 1
            with torch.set_grad_enabled(last_sweep):
                new = scratch[sweep % 2]
                for group, (left, right) in zip(self.chain_groups, inputs):
                    n = len(group)
                    h_in = current[group.previous_node].reshape(n * B, H)     # htilde(i-1)_{n-2}
                    h_odd = cell(left, h_in)                      # htilde(i)_{n-1} = f_0(htilde(i-1)_{n-2}, x_{n-2})
                    h_even = cell(right, h_odd)                   # htilde(i)_n     = f_0(htilde(i)_{n-1},   x_{n-1})
                    new[group.node] = h_even.detach().view(n, B, H).to(new.dtype)
                    if not last_sweep:
                        continue
                    # loss after iteration K, times the weight w:
                    #   (1/H) sum_{n<N} ||htilde(K)_n - hbar_n||^2  -  log p(y | htilde(K)_N)
                    # odd position:   htilde(K)_{n-1} - hbar_{n-1}
                    d_odd = (h_odd - state[group.node].reshape(n * B, H)).view(n, B, H)
                    losses.append(w * (d_odd * d_odd).mean(dim=(1, 2)).sum())
                    if group.is_output:                           # n = N: no state target, -log p(y | htilde(K)_N)
                        losses.append(w * F.cross_entropy(readout(h_even), labels.repeat(n), reduction="sum") / B)
                    else:
                        # even position:  htilde(K)_n - hbar_n
                        d_even = (h_even - state[group.even_position].reshape(n * B, H)).view(n, B, H)
                        losses.append(w * (d_even * d_even).mean(dim=(1, 2)).sum())
            current = new
        return losses

    # ---- deployed model ---------------------------------------------------------------------------------------

    def deployed(self, x):
        """The model used at inference: the depth-0 cell rolled over the N steps, then the depth-0 readout."""
        B = x.size(0)
        seq = x.view(B, self.num_steps, self.cols)
        cell = self.levels[0].cell
        h = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype)      # h_0 = 0
        for t in range(self.num_steps):
            h = cell(seq[:, t, :], h)                             # h_{t+1} = f_0(h_t, x_t)
        return self.levels[0].readout(h)


# =====================================================================================================================
# BPTT baseline
# =====================================================================================================================

class BPTTBaseline(nn.Module):
    """The deployed chain trained directly: the same cell rolled over the N steps, classified from the final state
    and trained by full backpropagation through time."""

    def __init__(self, cols, hidden_size, num_steps, cell):
        super().__init__()
        self.cell = CELLS[cell](cols, hidden_size)
        self.head = nn.Linear(hidden_size, N_CLASSES)
        self.hidden_size, self.num_steps, self.cols = hidden_size, num_steps, cols

    def forward(self, x):
        B = x.size(0)
        seq = x.view(B, self.num_steps, self.cols)
        h = x.new_zeros(B, self.hidden_size)
        for t in range(self.num_steps):
            h = self.cell(seq[:, t, :], h)
        return self.head(h)


# =====================================================================================================================
# Data
# =====================================================================================================================

def loaders(batch_size):
    """Train / validation / test loaders. Validation is a fixed 5,000-image split of the training set."""
    tfm = transforms.ToTensor()
    train_full = datasets.MNIST("./data", train=True, download=True, transform=tfm)
    test = datasets.MNIST("./data", train=False, download=True, transform=tfm)
    train, val = torch.utils.data.random_split(
        train_full, [len(train_full) - VAL_SIZE, VAL_SIZE], generator=torch.Generator().manual_seed(SPLIT_SEED))
    return (DataLoader(train, batch_size, shuffle=True, num_workers=4, pin_memory=True),
            DataLoader(val, batch_size, shuffle=False, num_workers=4, pin_memory=True),
            DataLoader(test, batch_size, shuffle=False, num_workers=4, pin_memory=True))


def prep(batch, device, total, perm):
    """Flatten an image batch to [B, total]: optional fixed pixel permutation (permuted MNIST), then zero-padding
    at the START up to `total` = N * cols, so that the N steps split evenly and the chain ends on real pixels."""
    B = batch.size(0)
    x = batch.reshape(B, N_PIXELS).to(device, non_blocking=True)
    if perm is not None:
        x = x[:, perm]
    return F.pad(x, (total - N_PIXELS, 0)) if total > N_PIXELS else x


# =====================================================================================================================
# Evaluation
# =====================================================================================================================

@torch.no_grad()
def eval_treeprop(model, loader, device, total, perm):
    """Accuracy (%) of every depth's tree readout, and of the deployed chain: ({depth: acc}, {0: acc})."""
    tree_correct, deployed_correct, count = {}, 0, 0
    for batch, y in loader:
        x = prep(batch, device, total, perm)
        y = y.to(device)
        logits_per_depth, _ = model(x, labels=None)
        for d, logits in logits_per_depth.items():
            tree_correct[d] = tree_correct.get(d, 0) + (logits.argmax(1) == y).sum().item()
        deployed_correct += (model.deployed(x).argmax(1) == y).sum().item()
        count += y.size(0)
    return ({d: 100 * tree_correct[d] / count for d in sorted(tree_correct)}, {0: 100 * deployed_correct / count})


@torch.no_grad()
def eval_baseline(model, loader, device, total, perm):
    correct, count = 0, 0
    for batch, y in loader:
        x = prep(batch, device, total, perm)
        y = y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        count += y.size(0)
    return 100 * correct / count


def avg_epoch(epoch_times):
    """Mean seconds per epoch, leaving out the first (warm-up) epoch when there is more than one."""
    warm = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    return sum(warm) / len(warm)


# =====================================================================================================================
# Training
# =====================================================================================================================

def main():
    ap = argparse.ArgumentParser(description="TreeProp-TT vs. BPTT on sequential / permuted sequential MNIST")
    ap.add_argument("--depth", type=int, required=True, help="tree depth D; the sequence has N = 2^D steps")
    ap.add_argument("--hidden_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", default="gru_manual", choices=sorted(CELLS),
                    help="gru_manual = GRU, ff = gateless Elman cell; used by TreeProp-TT and by the baseline")
    ap.add_argument("--permute", action="store_true",
                    help="permuted MNIST: one fixed random permutation of the 784 pixels, for both methods")
    ap.add_argument("--perm_seed", type=int, default=1234, help="seed of that permutation")
    ap.add_argument("--cc_weight", type=float, default=0.0,
                    help="weight of the consistency terms on the depth-0 chain (0 = tree only, 'K = 0')")
    ap.add_argument("--cc_iters", type=int, default=1,
                    help="number of consistency sweeps K; only the last one is differentiated")
    ap.add_argument("--treeprop_only", action="store_true", help="train TreeProp-TT only, skip the BPTT baseline")
    ap.add_argument("--baseline_only", action="store_true", help="train the BPTT baseline only")
    ap.add_argument("--base_patience", type=int, default=20,
                    help="baseline early stopping: stop once validation accuracy has not improved for this many epochs")
    ap.add_argument("--bf16", action="store_true", help="train under bfloat16 autocast (CUDA only)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = None
    if args.permute:
        perm = torch.randperm(N_PIXELS, generator=torch.Generator().manual_seed(args.perm_seed)).to(dev)
    H, D = args.hidden_size, args.depth
    num_nodes = 2 ** D                                # N, the number of steps
    cols = (N_PIXELS + num_nodes - 1) // num_nodes    # ceil(784 / N): pixels per step
    total = num_nodes * cols                          # padded input length (>= 784)
    tr, va, te = loaders(args.batch_size)

    def run_epochs(model, step_fn):
        """Train `model` with AdamW; after every epoch yield (epoch, list of epoch times in seconds)."""
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        ep_times = []
        for ep in range(1, args.epochs + 1):
            model.train()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for batch, y in tr:
                x = prep(batch, dev, total, perm)
                y = y.to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(args.bf16 and dev.type == "cuda")):
                    loss = step_fn(model, x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ep_times.append(time.time() - t0)
            yield ep, ep_times

    # Log format. The fixed fields (cosine, pred_noise, W, cauchy, aux) belong to options this script does not
    # have; they are printed because the plotting scripts parse these lines. "seq0" is the deployed chain,
    # "tree" a tree readout, VALSEL the test accuracy at the best validation evaluation, TESTMAX the best test
    # accuracy over all evaluations.

    # ---------------- TreeProp-TT ----------------
    if not args.baseline_only:
        treeprop = TreePropTT(D, H, cols, args.cell, cc_weight=args.cc_weight, cc_iters=args.cc_iters).to(dev)
        print(f"DEPTH SWEEP D={D} | num_nodes={num_nodes} cols={cols} total={total} pad={total-784} H={H} cell={args.cell} permute={args.permute} | "
              f"cosine=False(knee=80) pred_noise=0.0 W=1 (ce_w=1.0) | "
              f"treeprop params={sum(p.numel() for p in treeprop.parameters())} dev={dev}", flush=True)
        best_tree = best_seq0 = 0.0                   # TESTMAX: best test accuracy over the evaluations
        best_tree_d = -1
        bv_seq0 = bv_seq0_test = bv_tree = bv_tree_test = 0.0   # VALSEL: chosen on validation, test reported there
        bv_seq0_ep = bv_tree_ep = 0
        bv_tree_d = -1
        treeprop_step = lambda m, x, y: torch.stack(m(x, labels=y)[1]).sum()
        for ep, ept in run_epochs(treeprop, treeprop_step):
            if ep == 1 or ep % 5 == 0:
                vtree, vseq = eval_treeprop(treeprop, va, dev, total, perm)
                tree, seq = eval_treeprop(treeprop, te, dev, total, perm)
                # VALSEL: pick the evaluation (and, for the tree, the depth) on validation; record test there
                if vseq.get(0, 0.0) > bv_seq0:
                    bv_seq0, bv_seq0_test, bv_seq0_ep = vseq.get(0, 0.0), seq.get(0, 0.0), ep
                v_best_d = max(vtree, key=vtree.get)
                if vtree[v_best_d] > bv_tree:
                    bv_tree, bv_tree_d, bv_tree_test, bv_tree_ep = vtree[v_best_d], v_best_d, tree[v_best_d], ep
                # TESTMAX
                ep_best_d = max(tree, key=tree.get)
                if tree[ep_best_d] > best_tree:
                    best_tree, best_tree_d = tree[ep_best_d], ep_best_d
                best_seq0 = max(best_seq0, seq.get(0, 0.0))
                tstr = " ".join(f"d{d}:{v:.1f}" for d, v in tree.items())
                sstr = " ".join(f"d{cd}:{v:.1f}" for cd, v in seq.items())
                print(f"[treeprop] Ep {ep:03d} | val seq0 {vseq.get(0, 0.0):.1f} tree@d{v_best_d} {vtree[v_best_d]:.1f} | "
                      f"tree[{tstr}] | seq[{sstr}] | "
                      f"VALSEL seq0 {bv_seq0_test:.2f}@ep{bv_seq0_ep} tree {bv_tree_test:.2f}@d{bv_tree_d} | "
                      f"TESTMAX seq0 {best_seq0:.2f} tree {best_tree:.2f} | avg_ep {avg_epoch(ept):.2f}s", flush=True)
        treeprop_t = avg_epoch(ept)

        if args.treeprop_only:
            print(f"FINAL cell={args.cell} permute={args.permute} D={D} num_nodes={num_nodes} cols={cols} | "
                  f"cosine=False pred_noise=0.0 W=1 "
                  f"cauchy=False aux=0.0 cc={args.cc_weight}x{args.cc_iters} | "
                  f"treeprop VALSEL seq0 val {bv_seq0:.2f}% -> test {bv_seq0_test:.2f}% @ep{bv_seq0_ep} "
                  f"tree val {bv_tree:.2f}% -> test {bv_tree_test:.2f}% @d{bv_tree_d} ep{bv_tree_ep} | "
                  f"TESTMAX best_seq0 {best_seq0:.2f}% best_tree {best_tree:.2f}% @d{best_tree_d} avg_ep {treeprop_t:.3f}s", flush=True)
            return

    # ---------------- BPTT baseline ----------------
    base = BPTTBaseline(cols, H, num_nodes, args.cell).to(dev)
    print(f"[BASE] BPTT baseline ({args.cell}) D={D} num_nodes={num_nodes} cols={cols} total={total} H={H} "
          f"params={sum(p.numel() for p in base.parameters())} patience={args.base_patience} dev={dev}", flush=True)
    best_base, best_base_ep = 0.0, 0                  # TESTMAX
    bv_base = bv_base_test = 0.0                      # VALSEL
    bv_base_ep = 0
    base_step = lambda m, x, y: F.cross_entropy(m(x), y)
    stop_ep = args.epochs
    for ep, ept in run_epochs(base, base_step):
        if ep == 1 or ep % 5 == 0:
            vacc = eval_baseline(base, va, dev, total, perm)
            acc = eval_baseline(base, te, dev, total, perm)
            if vacc > bv_base + 1e-6:
                bv_base, bv_base_test, bv_base_ep = vacc, acc, ep
            if acc > best_base + 1e-6:
                best_base, best_base_ep = acc, ep
            print(f"[BASE] Ep {ep:03d} | val {vacc:.2f} test {acc:.2f} | "
                  f"VALSEL {bv_base_test:.2f}@ep{bv_base_ep} | TESTMAX {best_base:.2f}@ep{best_base_ep} | "
                  f"avg_ep {avg_epoch(ept):.2f}s", flush=True)
            if ep - bv_base_ep >= args.base_patience:    # early stopping on validation accuracy
                stop_ep = ep
                print(f"[BASE] CONVERGED: no val improvement in {args.base_patience} ep -> stop at ep {ep} "
                      f"(val {bv_base:.2f}% -> test {bv_base_test:.2f}% @ep{bv_base_ep})", flush=True)
                break
    base_t = avg_epoch(ept)

    if args.baseline_only:
        print(f"FINAL cell={args.cell} permute={args.permute} D={D} num_nodes={num_nodes} cols={cols} H={H} | "
              f"BASELINE VALSEL val {bv_base:.2f}% -> test {bv_base_test:.2f}% @ep{bv_base_ep} | "
              f"TESTMAX {best_base:.2f}% @ep{best_base_ep} converged_at {stop_ep} avg_ep {base_t:.3f}s", flush=True)
        return

    print(f"FINAL cell={args.cell} permute={args.permute} D={D} num_nodes={num_nodes} cols={cols} | "
          f"treeprop VALSEL seq0 {bv_seq0_test:.2f}% tree {bv_tree_test:.2f}%@d{bv_tree_d} | "
          f"TESTMAX seq0 {best_seq0:.2f}% tree {best_tree:.2f}%@d{best_tree_d} avg_ep {treeprop_t:.3f}s | "
          f"BASELINE VALSEL {bv_base_test:.2f}%@ep{bv_base_ep} TESTMAX {best_base:.2f}%@ep{best_base_ep} "
          f"converged_at {stop_ep} avg_ep {base_t:.3f}s", flush=True)


if __name__ == "__main__":
    main()
