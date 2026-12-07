import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .m1graph import M1Graph, M1Node
from .gpt2 import GPT2Block

def kl_gaussian_dist(logits, targets, var_pred, var_target, reduction="mean"):
    """
    KL(q || p) where:
      q = N(targets, var_target I)
      p = N(logits, var_pred I)

    logits:  [B, T, H]
    targets: [B, T, H]
    var_pred: scalar (float or tensor)
    var_target: scalar
    """

    diff_sq = (targets - logits).pow(2).sum(dim=-1)  # [B, T]
    H = logits.size(-1)

    kl = 0.5 * (
        H * math.log((var_pred + 1e-8) / (var_target + 1e-8))
        + (H * var_target + diff_sq) / (var_pred + 1e-8)
        - H
    )

    if reduction == "mean":
        return kl.mean()/H
    elif reduction == "sum":
        return kl.sum()/H
    else:
        return kl

class GPT2BlockStack(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, dropout, use_mlp=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            GPT2Block(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=4 * d_model,
                dropout=dropout,
                use_mlp=use_mlp,
            )
            for _ in range(n_layers)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


# ===================== Node =====================

class GPT2_M1_Node(M1Node):
    """
    TreeProp node for Transformer model.

    Hidden nodes:
        - left: GPT2Block
        - right: GPT2Block
        - loss: KL / MSE-style local loss

    Output nodes:
        - left: GPT2Block
        - right: LM head
        - loss: per token CE
    """

    def __init__(
        self,
        left_parent,
        index,
        depth,
        number_of_nodes,
        layers_per_block=2,
        n_hidden=512,
        tree_depth=2,
        vocab_size=50257,
        n_heads=8,
        dropout=0.1,
        use_mlp=True,
        share_lm_head=True,
        delta=0.05,
        use_right_norm=True,
        scale_u_right=1.0,
        train_depth0_ce_only=False,
        train_depth0_kl_only=False,
        discard_all_kl_loss=False,
        use_noise=False,
        noise_std=0.0,
        noise_schedule="constant",
        use_variance_loss_scaling=False,
        kl_loss_scale=1.0,
    ):
        super().__init__(left_parent, index, depth, left_model=None, right_model=None)

        # New: arbitrary graph endpoint
        self.number_of_nodes = number_of_nodes

        self.layers_per_block = layers_per_block
        self.n_hidden = n_hidden
        self.vocab_size = vocab_size
        self.tree_depth = tree_depth
        self.n_heads = n_heads
        self.dropout = dropout
        self.use_mlp = use_mlp

        self.has_output = False
        self.input_type = "hidden"

        self.left_model = None
        self.right_model = None
        self.rightfwd_model = None

        self.mean_activation = None
        self.sampled_activation = None
        self.current_act_right = None

        self.ln_f = nn.LayerNorm(self.n_hidden)
        self.u_right_norm = nn.LayerNorm(self.n_hidden) if use_right_norm else None

        self.share_lm_head = share_lm_head
        self.delta = delta
        self.use_right_norm = use_right_norm
        self.scale_u_right = scale_u_right
        self.train_depth0_ce_only = train_depth0_ce_only
        self.train_depth0_kl_only = train_depth0_kl_only
        self.discard_all_kl_loss = discard_all_kl_loss

        self.use_noise = use_noise
        self.noise_std = noise_std
        self.noise_schedule = noise_schedule

        self.use_variance_loss_scaling = use_variance_loss_scaling
        self.kl_loss_scale = kl_loss_scale

    def _is_leftmost_path(self):
        """
        For arbitrary num_nodes, raw-input node is detected by boundary parent 0.
        Do not use self.index == 2 ** self.depth.
        """
        return self.left_parent is not None and self.left_parent.index == 0

    def configure_node(self, root_node):
        is_root = self.index == root_node.index

        self.is_leftmost = self._is_leftmost_path()

        # For arbitrary num_nodes, output boundary is self.number_of_nodes.
        # Do not use 2 ** self.tree_depth.
        self.has_output = (
            self.right_parent is not None
            and self.right_parent.index == self.number_of_nodes
        )

        self.input_type = "raw" if self.is_leftmost else "hidden"

        if self.left_parent is not None or is_root:
            self.left_model = GPT2BlockStack(
                n_layers=self.layers_per_block,
                d_model=self.n_hidden,
                n_heads=self.n_heads,
                dropout=self.dropout,
                use_mlp=self.use_mlp,
            )

            if self.has_output:
                if not self.share_lm_head:
                    self.right_model = nn.Linear(
                        self.n_hidden,
                        self.vocab_size,
                        bias=False,
                    )
                else:
                    self.right_model = None
            else:
                self.rightfwd_model = GPT2BlockStack(
                    n_layers=self.layers_per_block,
                    d_model=self.n_hidden,
                    n_heads=self.n_heads,
                    dropout=self.dropout,
                    use_mlp=self.use_mlp,
                )

    def get_noise_std(self):
        if not self.use_noise or self.noise_std <= 0:
            return 0.0

        if self.noise_schedule == "constant":
            return self.noise_std

        elif self.noise_schedule == "depthwise":
            scale = math.sqrt((2 ** (self.tree_depth - self.depth)))
            return self.noise_std * scale

        elif self.noise_schedule == "depthwise_inv":
            # Inverse depth-dependent noise schedule.
            scale = math.sqrt((2 ** self.depth))
            return self.noise_std * scale

        else:
            raise ValueError(f"Unknown noise_schedule: {self.noise_schedule}")

    def add_noise(self, x):
        std = self.get_noise_std()
        if std <= 0:
            return x

        # Gaussian posterior noise scaling
        std = std * math.sqrt(0.5)
        return x + std * torch.randn_like(x)

    def forward_q(
        self,
        left_input,
        labels=None,
        lm_head=None,
        vocab_size=None,
        ignore_index=-100,
        wandb_log=False,
    ):
        results = []

        if self.left_model is None:
            return results

        act_left = self.left_model(left_input)

        if labels is not None:
            if self.has_output:
                z = self.ln_f(act_left)
                if self.share_lm_head:
                    logits = lm_head(z)
                else:
                    raise NotImplementedError(
                        "Need to implement feedback if shared lm head is False"
                    )
                V = logits.size(-1)
                B, T, _ = logits.shape
                loss_ce = F.cross_entropy(
                    logits.reshape(-1, V),
                    labels.reshape(-1),
                    ignore_index=ignore_index,
                )
                p_out = F.softmax(logits, dim=-1)
                error_y = (-p_out).to(torch.promote_types(p_out.dtype, torch.float32))
                _lab = labels.reshape(-1)
                _valid = _lab != ignore_index
                _ev = error_y.view(-1, vocab_size)
                _rows = torch.arange(_lab.numel(), device=labels.device)
                _ev[_rows[_valid], _lab[_valid]] += 1.0
                # ignored positions contribute nothing, as in the CE they stand in for;
                # mean over valid tokens (== B*T when nothing is ignored)
                error_y.mul_(_valid.view(B, T, 1))   # in place: no 2nd [B,T,V] buffer
                u_lm = (error_y @ lm_head.weight) / _valid.sum().clamp_min(1)
                u_right = u_lm
                local_loss = loss_ce if self.depth==0 or not self.train_depth0_ce_only else None
                mean_activation = act_left + 0.5 * (self.scale_u_right * u_right)
                activation = self.add_noise(mean_activation)
            else:
                local_target = self.right_parent.mean_activation
                logits = self.rightfwd_model(act_left)
                var_target = 1.0
                var_logits = 1.0
                if self.use_variance_loss_scaling:
                    loss_amp = var_logits
                else:
                    loss_amp = self.kl_loss_scale
                local_loss = loss_amp * kl_gaussian_dist(
                    targets=local_target,
                    logits=logits,
                    var_pred=var_logits,
                    var_target=var_target,
                )
                u_right = -torch.autograd.grad(
                    outputs=local_loss,
                    inputs=act_left,
                    retain_graph=True,
                    create_graph=False,
                    allow_unused=False,
                )[0]
                if self.discard_all_kl_loss:
                    local_loss = None
                else:
                    local_loss = local_loss if self.depth==0 or not self.train_depth0_kl_only else None
                mean_activation = act_left + 0.5 * (self.scale_u_right * u_right)
                if self.use_noise:
                    sigma = self.get_noise_std()
                    activation = (
                        mean_activation
                        + math.sqrt(0.5) * sigma * torch.randn_like(mean_activation)
                    )
                else:
                    activation = mean_activation
                if self.depth == 0 and not self.discard_all_kl_loss:
                    local_loss += F.mse_loss(act_left, mean_activation.detach())
            if wandb_log:
                import wandb
                act_norm = act_left.norm(dim=-1)
                u_norm = u_right.norm(dim=-1)
                ratio = u_norm / (act_norm + 1e-6)
                wandb.log({
                    f"node_{self.index}/has_output": self.has_output,
                    f"node_{self.index}/act_left_norm": act_norm.mean().item(),
                    f"node_{self.index}/u_right_norm": u_norm.mean().item(),
                    f"node_{self.index}/ratio": ratio.mean().item(),
                })
        else:
            if self.has_output:
                z = self.ln_f(act_left)
                logits = lm_head(z) if self.share_lm_head else self.right_model(z)
            else:
                z = act_left
                logits = self.rightfwd_model(z)
            mean_activation = act_left
            activation = act_left
            local_loss = None
        self.mean_activation = mean_activation
        self.sampled_activation = activation
        results.append({
            "node": self,
            "logits": logits if self.has_output else None,
            "local_loss": local_loss,
            "activation": activation,
        })
        return results
# ===================== Grouped (parallel) tree execution =====================
# Same-depth TreeProp nodes are independent, so a whole depth can run as ONE batched call.
# Each node keeps its own weights, so we stack per-node parameters (torch.stack keeps the
# grad connection to the originals) and run grouped ops (bmm / folded-batch SDPA / grouped
# LayerNorm) that replicate GPT2Block.forward exactly. Output matches the serial per-node
# path up to fp (verify with dropout=0 and use_noise=false); only the matmuls are batched.
# Critical path = tree depth = O(log N).

def _gstack(mods, getter):
    return torch.stack([getter(m) for m in mods], dim=0)

def _glinear(x, W, b):
    # x:[N,M,in], W:[N,out,in], b:[N,out] -> [N,M,out]
    y = torch.bmm(x, W.transpose(1, 2))
    return y + b.unsqueeze(1) if b is not None else y

def _gln(x, w, b, eps=1e-5):
    # grouped LayerNorm over last dim. x:[N,B,T,H], w/b:[N,H] (population var, matches nn.LayerNorm)
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    xn = (x - mu) / torch.sqrt(var + eps)
    return xn * w[:, None, None, :] + b[:, None, None, :]

def _grouped_block(x, blocks, training):
    """Replicate GPT2Block.forward for a group of N distinct-weight blocks. x:[N,B,T,H]."""
    N, B, T, H = x.shape
    blk0 = blocks[0]
    nh = blk0.self_attn.num_heads
    hd = H // nh
    p = float(blk0.dropout.p)
    # --- attention (pre-LN) ---
    h = _gln(x, _gstack(blocks, lambda m: m.ln1.weight), _gstack(blocks, lambda m: m.ln1.bias))
    hf = h.reshape(N, B * T, H)
    qkv = _glinear(hf,
                   _gstack(blocks, lambda m: m.self_attn.in_proj_weight),
                   _gstack(blocks, lambda m: m.self_attn.in_proj_bias))      # [N,B*T,3H]
    q, k, v = qkv.split(H, dim=-1)
    def heads(t):
        return t.reshape(N, B, T, nh, hd).permute(0, 1, 3, 2, 4).reshape(N * B, nh, T, hd)
    attn = F.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                          is_causal=True, dropout_p=(p if training else 0.0))
    attn = attn.reshape(N, B, nh, T, hd).permute(0, 1, 3, 2, 4).reshape(N, B * T, H)
    ao = _glinear(attn,
                  _gstack(blocks, lambda m: m.self_attn.out_proj.weight),
                  _gstack(blocks, lambda m: m.self_attn.out_proj.bias)).reshape(N, B, T, H)
    x = x + F.dropout(ao, p, training=training)
    # --- mlp ---
    if blk0.use_mlp:
        h2 = _gln(x, _gstack(blocks, lambda m: m.ln2.weight),
                     _gstack(blocks, lambda m: m.ln2.bias)).reshape(N, B * T, H)
        m1 = F.gelu(_glinear(h2, _gstack(blocks, lambda m: m.mlp[0].weight),
                                 _gstack(blocks, lambda m: m.mlp[0].bias)))
        m2 = _glinear(m1, _gstack(blocks, lambda m: m.mlp[2].weight),
                          _gstack(blocks, lambda m: m.mlp[2].bias))
        x = x + F.dropout(m2.reshape(N, B, T, H), p, training=training)
    return x

def _grouped_stack(x, stacks, training):
    """Apply a group of N distinct-weight GPT2BlockStacks, layer by layer. x:[N,B,T,H]."""
    L = len(stacks[0].blocks)
    for li in range(L):
        x = _grouped_block(x, [s.blocks[li] for s in stacks], training)
    return x


class GPT2_M1Graph(M1Graph):
    def __init__(
        self,
        depth=2,
        num_layers=None,
        vocab_size=50257,
        layers_per_block=1,
        n_hidden=512,
        n_heads=8,
        max_seq_len=1024,
        dropout=0.1,
        use_mlp=True,
        weight_tying=True,
        share_lm_head=True,
        delta=0.05,
        use_right_norm=True,
        scale_u_right=1.0,
        train_depth0_ce_only=False,
        train_depth0_kl_only=False,
        discard_all_kl_loss=False,
        use_noise=False,
        noise_std=0.0,
        noise_schedule="constant",
        use_variance_loss_scaling=False,
        kl_loss_scale=1.0,
    ):
        if not share_lm_head:
            raise ValueError("TreeProp training requires share_lm_head=True")
        self.vocab_size = vocab_size
        self.n_hidden = n_hidden
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.use_mlp = use_mlp
        self.weight_tying = weight_tying
        self.share_lm_head = share_lm_head
        self.delta = delta
        self.use_right_norm = use_right_norm
        self.scale_u_right = scale_u_right
        self.train_depth0_ce_only = train_depth0_ce_only
        self.train_depth0_kl_only = train_depth0_kl_only
        self.discard_all_kl_loss = discard_all_kl_loss
        self.use_noise=use_noise
        self.noise_std=noise_std
        self.noise_schedule=noise_schedule
        self.use_variance_loss_scaling=use_variance_loss_scaling
        self.kl_loss_scale=kl_loss_scale

        if num_layers is None:
            # Complete tree from depth
            num_layers = (2 ** depth - 1) * layers_per_block

        self.num_layers = num_layers
        self.layers_per_block = layers_per_block
        if layers_per_block != 1:
            raise ValueError(
                "For exact num_layers control, use layers_per_block=1. "
                "Otherwise num_layers accounting becomes ambiguous.")

        self.number_of_nodes = num_layers + 1
        self.depth = math.ceil(math.log2(self.number_of_nodes))

        super().__init__(
            depth=self.depth,
            num_nodes=self.number_of_nodes,
            node_class=self._create_node,
        )
        # Embeddings
        self.tok_emb = nn.Embedding(vocab_size, n_hidden)
        self.pos_emb = nn.Embedding(max_seq_len, n_hidden)
        self.drop = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(n_hidden)

        if self.share_lm_head:
            self.shared_lm_head = nn.Linear(n_hidden, vocab_size, bias=False)
        else:
            self.shared_lm_head = None


        self._configure_all_nodes()

    def _create_node(self, left_parent, index, depth, left_model=None, right_model=None):
        return GPT2_M1_Node(
            left_parent=left_parent,
            index=index,
            depth=depth,
            number_of_nodes=self.number_of_nodes,
            layers_per_block=self.layers_per_block,
            n_hidden=self.n_hidden,
            tree_depth=self.depth,
            vocab_size=self.vocab_size,
            n_heads=self.n_heads,
            dropout=self.dropout,
            use_mlp=self.use_mlp,
            share_lm_head=self.share_lm_head,
            delta=self.delta,
            use_right_norm=self.use_right_norm,
            scale_u_right=self.scale_u_right,
            train_depth0_ce_only=self.train_depth0_ce_only,
            train_depth0_kl_only=self.train_depth0_kl_only,
            discard_all_kl_loss=self.discard_all_kl_loss,
            use_noise=self.use_noise,
            noise_std=self.noise_std,
            noise_schedule=self.noise_schedule,
            use_variance_loss_scaling=self.use_variance_loss_scaling,
            kl_loss_scale=self.kl_loss_scale,
        )

    def _configure_all_nodes(self):
        for node in self.nodes:
            if node is not None:
                node.configure_node(self.root)

    # ----- deployed chain -----

    def deployed_chain(self, level=0):
        """Blocks of the level-`level` Markov chain, in order, and its output node.

        The chain visits node 0 (raw embeddings) and then every active node with
        depth >= level in index order. Transition a -> b is b.left_model when b's left
        parent is a (b was trained on a's state), otherwise a.rightfwd_model when a's
        right parent is b (a's prediction of b's state). Level 0 is the deployed model
        and has exactly num_layers transitions; on even L it starts with node 1's
        left_model, to preserve the exact layer count.
        """
        byi = {n.index: n for n in self.nodes if n is not None}
        seq = [0] + sorted(n.index for n in self.nodes
                           if n is not None and n.left_model is not None and n.depth >= level
                           and 0 < n.index < self.number_of_nodes)
        mods = []
        for a, b in zip(seq, seq[1:]):
            na, nb = byi[a], byi[b]
            if nb.left_parent is not None and nb.left_parent.index == a:
                mods.append(nb.left_model)
            elif (na.right_parent is not None and na.right_parent.index == b
                  and getattr(na, "rightfwd_model", None) is not None):
                mods.append(na.rightfwd_model)
            else:
                raise RuntimeError(f"level-{level} chain: no transition {a} -> {b}")
        out = byi[seq[-1]]
        if not out.has_output:
            raise RuntimeError(f"level-{level} chain ends at node {out.index}, which has no output")
        return mods, out


    def embed(self, input_ids):
        T = input_ids.shape[1]
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0)
        return self.emb_norm(self.drop(self.tok_emb(input_ids) + self.pos_emb(pos)))

    def run_chain(self, x, level=0):
        """Apply the level-`level` chain to embedded input x and return logits."""
        mods, out = self.deployed_chain(level)
        for m in mods:
            x = m(x)
        x = out.ln_f(x)
        return self.shared_lm_head(x) if self.share_lm_head else out.right_model(x)

    # ----- weight init -----

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def reset_states(self):
        for node in self.nodes:
            if node is None: continue
            node.current_act_right = None
            node.mean_activation= None
            node.sampled_activation = None

    # ----- TreeProp forward -----
    def forward_q(self, input_ids, labels=None, ignore_index=-100, wandb_log=False):
        if getattr(self, "parallel", False):
            return self._forward_q_parallel(input_ids, labels=labels,
                                            ignore_index=ignore_index, wandb_log=wandb_log)
        return self._forward_q_serial(input_ids, labels=labels,
                                      ignore_index=ignore_index, wandb_log=wandb_log)

    def _forward_q_parallel(self, input_ids, labels=None, ignore_index=-100, wandb_log=False):
        """Depth-batched equivalent of _forward_q_serial. Same-depth interior nodes run as
        one grouped call; output nodes reuse the per-node path (>=1/depth, and they double as
        parents). Identical to the serial path up to fp (dropout=0, noise off)."""
        from collections import defaultdict
        self.reset_states()
        device = input_ids.device
        B, T = input_ids.shape
        pos = torch.arange(0, T, device=device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        h = self.emb_norm(self.drop(h))
        training = self.drop.training
        active = [n for n in self.nodes if n is not None and n.left_model is not None]
        by_depth = defaultdict(list)
        for n in active:
            by_depth[n.depth].append(n)
        all_results, path_logits = [], {}

        def record_logits(node, logits):
            path, cur = [], node
            while cur is not None:
                path.append(cur.index); cur = cur.left_parent
            path_logits[tuple(reversed(path))] = logits.clone()

        for d in sorted(by_depth.keys(), reverse=True):          # high depth first
            group = by_depth[d]
            outputs = [n for n in group if n.has_output]
            interior = [n for n in group if not n.has_output]

            # output nodes: exact per-node path (they also serve as parents for children)
            for n in outputs:
                left_in = h if n.input_type == "raw" else n.left_parent.sampled_activation
                for r in n.forward_q(left_in, labels=labels, lm_head=self.shared_lm_head,
                                     vocab_size=self.vocab_size, ignore_index=ignore_index,
                                     wandb_log=wandb_log):
                    all_results.append(r)
                    if r["logits"] is not None:
                        record_logits(r["node"], r["logits"])

            if not interior:
                continue

            # interior nodes: one grouped call
            ins = []
            for n in interior:
                li = h if n.input_type == "raw" else n.left_parent.sampled_activation
                ins.append(li)
            x_in = torch.stack(ins, 0)                                   # [Ni,B,T,H]
            act_left = _grouped_stack(x_in, [n.left_model for n in interior], training)

            if labels is None:
                for i, n in enumerate(interior):
                    n.mean_activation = act_left[i]
                    n.sampled_activation = act_left[i]
                continue

            logits_g = _grouped_stack(act_left, [n.rightfwd_model for n in interior], training)
            targets = torch.stack([n.right_parent.mean_activation for n in interior], 0)
            n0 = interior[0]
            loss_amp = 1.0 if n0.use_variance_loss_scaling else n0.kl_loss_scale   # var_logits=1.0
            ni = len(interior)
            kl_tot = [loss_amp * kl_gaussian_dist(targets=targets[i], logits=logits_g[i],
                                                  var_pred=1.0, var_target=1.0) for i in range(ni)]
            grad_sum = torch.stack(kl_tot).sum()
            u_right = -torch.autograd.grad(grad_sum, act_left, retain_graph=True,
                                           create_graph=False)[0]
            mean_act = act_left + 0.5 * (n0.scale_u_right * u_right)
            if n0.use_noise:
                sigma = n0.get_noise_std()
                activation = mean_act + math.sqrt(0.5) * sigma * torch.randn_like(mean_act)
            else:
                activation = mean_act
            for i, n in enumerate(interior):
                n.mean_activation = mean_act[i]
                n.sampled_activation = activation[i]
                # same gating and targets as the serial GPT2_M1_Node.forward_q
                if n.discard_all_kl_loss or (n.depth != 0 and n.train_depth0_kl_only):
                    loss_i = None
                else:
                    loss_i = kl_tot[i]
                if n.depth == 0 and not n.discard_all_kl_loss:
                    tgt = mean_act[i].detach()
                    loss_i = loss_i + F.mse_loss(act_left[i], tgt)
                all_results.append({"node": n, "logits": None, "local_loss": loss_i, "activation": activation[i]})

        local_losses = [r["local_loss"] for r in all_results if r["local_loss"] is not None]
        total_loss = torch.stack(local_losses).sum() if local_losses else None
        return path_logits, total_loss

    def _forward_q_serial(self, input_ids, labels=None, ignore_index=-100,wandb_log=False):
        self.reset_states()
        device = input_ids.device
        B, T = input_ids.shape
        pos = torch.arange(0, T, device=device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        h = self.emb_norm(self.drop(h))
        active_nodes = [n for n in self.nodes if n is not None and n.left_model is not None]
        all_results = []
        path_logits = {}
        for node in sorted(active_nodes, key=lambda n: -n.depth):
            left_in = h if node.input_type == "raw" else node.left_parent.sampled_activation
            node_results = node.forward_q(
                left_in,
                labels=labels,
                lm_head=self.shared_lm_head,
                vocab_size=self.vocab_size,
                ignore_index=ignore_index,
                wandb_log=wandb_log,
            )
            all_results.extend(node_results)
            for r in node_results:
                if r["logits"] is not None:
                    path = []
                    cur = r["node"]
                    while cur is not None:
                        path.append(cur.index)
                        cur = cur.left_parent
                    path = tuple(reversed(path))  # (1,2,4)
                    path_logits[path] = r["logits"].clone()
        local_losses = [r["local_loss"] for r in all_results if r["local_loss"] is not None]
        total_loss = torch.stack(local_losses).sum() if local_losses else None
        return path_logits, total_loss

    @torch.no_grad()
    def forward_inference(self, input_ids):
        path_logits, _ = self.forward_q(input_ids, labels=None)
        return path_logits

    @torch.no_grad()
    def forward_sequential_level(self, input_ids, level):
        """Roll out the level-`level` subchain: the Markov chain over nodes with tree
        depth >= `level` (see deployed_chain). Level 0 is the deployed chain; higher
        levels are the tree's shorter interval-predictor chains."""
        if not any(n is not None and n.left_model is not None and n.depth >= level
                   and 0 < n.index < self.number_of_nodes for n in self.nodes):
            return None
        return self.run_chain(self.embed(input_ids), level)

    def forward_sequential(self, input_ids):
        return self.run_chain(self.embed(input_ids), 0)


class ModelWrapper(nn.Module):
    def __init__(self, m1g):
        super().__init__()
        self.m1_graph = m1g
        # Register all modules from graph
        for i, node in enumerate(m1g.nodes):
            if node is None:
                continue
            if getattr(node, "left_model", None) is not None:
                self.add_module(f"node_{i}_left", node.left_model)
            if getattr(node, "rightfwd_model", None) is not None:
                self.add_module(f"node_{i}_rightfwd", node.rightfwd_model)
            if getattr(node, "ln_f", None) is not None:
                self.add_module(f"node_{i}_ln_f", node.ln_f)
            if getattr(node, "u_right_norm", None) is not None:
                self.add_module(f"node_{i}_u_right_norm", node.u_right_norm)

        self.tok_emb = m1g.tok_emb
        self.pos_emb = m1g.pos_emb
        self.drop = m1g.drop
        self.emb_norm = m1g.emb_norm
        self.shared_lm_head = m1g.shared_lm_head
        self.apply(m1g._init_weights)
        if m1g.weight_tying and self.shared_lm_head is not None:
            self.shared_lm_head.weight = self.tok_emb.weight

    def forward(self, x, labels=None,log_wandb=False):
        return self.m1_graph.forward_q(x, labels=labels,wandb_log=log_wandb)
    def forward_inference(self, x):
        return self.m1_graph.forward_inference(x)
    def forward_sequential(self, x):
        return self.m1_graph.forward_sequential(x)
