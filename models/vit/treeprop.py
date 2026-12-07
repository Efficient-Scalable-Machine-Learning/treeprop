import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.m1graph import M1Graph, M1Node
from .backbone import PatchEmbed, ViTBlock


def kl_gaussian_dist(logits, targets, var_pred=1.0, var_target=1.0):
    diff_sq = (targets - logits).pow(2).sum(dim=-1)
    H = logits.size(-1)

    kl = 0.5 * (
        H * math.log((var_pred + 1e-8) / (var_target + 1e-8))
        + (H * var_target + diff_sq) / (var_pred + 1e-8)
        - H
    )
    return kl.mean() / H

class ViTBlockStack(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, dropout=0.1, use_mlp=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            ViTBlock(d_model, n_heads, dropout, use_mlp)
            for _ in range(n_layers)
        ])
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class ViT_M1_Node(M1Node):
    def __init__(
        self,
        left_parent,
        index,
        depth,
        number_of_nodes=8,
        layers_per_block=1,
        n_hidden=128,
        tree_depth=3,
        num_classes=10,
        n_heads=4,
        dropout=0.1,
        use_mlp=True,
        scale_u_right=0.5,
        scale_u_left=1.0,
        train_depth0_ce_only=False,
        train_depth0_kl_only=False,
        discard_all_kl_loss=False,
        use_noise=False,
        noise_std=0.0,
        noise_schedule="constant",
        kl_loss_scale=1.0,
    ):
        super().__init__(left_parent, index, depth, left_model=None, right_model=None)

        self.number_of_nodes = number_of_nodes
        self.layers_per_block = layers_per_block
        self.n_hidden = n_hidden
        self.tree_depth = tree_depth
        self.num_classes = num_classes
        self.n_heads = n_heads
        self.dropout = dropout
        self.use_mlp = use_mlp

        self.scale_u_right = scale_u_right
        self.scale_u_left = scale_u_left
        self.train_depth0_ce_only = train_depth0_ce_only
        self.train_depth0_kl_only = train_depth0_kl_only
        self.discard_all_kl_loss = discard_all_kl_loss

        self.use_noise = use_noise
        self.noise_std = noise_std
        self.noise_schedule = noise_schedule
        self.kl_loss_scale = kl_loss_scale

        self.left_model = None
        self.rightfwd_model = None
        self.right_model = None

        self.has_output = False
        self.input_type = "hidden"

        self.mean_activation = None
        self.sampled_activation = None

        self.ln_f = nn.LayerNorm(n_hidden)

    def _is_leftmost_path(self):
        return self.left_parent is not None and self.left_parent.index == 0

    def configure_node(self, root_node):
        is_root = self.index == root_node.index
        self.is_leftmost = self._is_leftmost_path()

        self.has_output = (
            self.right_parent is not None
            and self.right_parent.index == self.number_of_nodes
        )

        self.input_type = "raw" if self.is_leftmost else "hidden"

        if self.left_parent is not None or is_root:
            self.left_model = ViTBlockStack(
                n_layers=self.layers_per_block,
                d_model=self.n_hidden,
                n_heads=self.n_heads,
                dropout=self.dropout,
                use_mlp=self.use_mlp,
            )

            if not self.has_output:
                self.rightfwd_model = ViTBlockStack(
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

        if self.noise_schedule == "depthwise":
            scale = math.sqrt(2 ** (self.tree_depth - self.depth))
            return self.noise_std * scale

        raise ValueError(f"Unknown noise_schedule: {self.noise_schedule}")

    def get_kl_variances(self):
        """Fixed unit variances for the Gaussian KL loss."""
        return 1.0, 1.0

    def add_noise(self, x):
        std = self.get_noise_std()
        if std <= 0:
            return x

        return x + math.sqrt(0.5) * std * torch.randn_like(x)

    def forward_q(
        self,
        left_input,
        labels=None,
        cls_head=None,
        num_classes=None,
    ):
        results = []
        if self.left_model is None:
            return results
        act_left = self.left_model(left_input)
        if labels is not None:
            if self.has_output:
                z = self.ln_f(act_left)
                pooled = z.mean(dim=1)
                logits = cls_head(pooled)
                loss_ce = F.cross_entropy(logits, labels)
                p_out = F.softmax(logits, dim=-1)
                error_y = F.one_hot(
                    labels,
                    num_classes=num_classes,
                ).float() - p_out
                B = labels.size(0)
                N = act_left.size(1)
                u_pooled = error_y @ cls_head.weight      # [B, H]
                u_right = u_pooled[:, None, :].expand_as(act_left) / (B * N)
                local_loss = (loss_ce if self.depth == 0 or not self.train_depth0_ce_only else None)
                mean_activation = self.scale_u_left * act_left + self.scale_u_right * u_right
                activation = self.add_noise(mean_activation)
            else:
                local_target = self.right_parent.mean_activation
                logits = self.rightfwd_model(act_left)
                var_pred, var_target = self.get_kl_variances()

                # Always compute KL because it is needed to construct u_right.
                loss_kl = self.kl_loss_scale * kl_gaussian_dist(
                    logits=logits,
                    targets=local_target,
                    var_pred=var_pred,
                    var_target=var_target,
                )

                u_right = -torch.autograd.grad(
                    outputs=loss_kl,
                    inputs=act_left,
                    retain_graph=True,
                    create_graph=False,
                    allow_unused=False,
                )[0]

                # Decide whether this KL contributes to the total training loss.
                if self.discard_all_kl_loss:
                    local_loss = None
                elif self.train_depth0_kl_only and self.depth != 0:
                    local_loss = None
                else:
                    local_loss = loss_kl

                mean_activation = self.scale_u_left * act_left + self.scale_u_right * u_right
                activation = self.add_noise(mean_activation)

        else:
            if self.has_output:
                z = self.ln_f(act_left)
                pooled = z.mean(dim=1)
                logits = cls_head(pooled)
            else:
                logits = None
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


class ViT_M1Graph(M1Graph):
    def __init__(
        self,
        depth=3,
        number_of_blocks=None,
        img_size=32,
        patch_size=4,
        num_classes=10,
        layers_per_block=1,
        n_hidden=128,
        n_heads=4,
        dropout=0.1,
        use_mlp=True,
        scale_u_right=0.5,
        scale_u_left=1.0,   
        train_depth0_ce_only=False,
        train_depth0_kl_only=False,
        discard_all_kl_loss=False,
        use_noise=False,
        noise_std=0.0,
        noise_schedule="constant",
        kl_loss_scale=1.0,
    ):
        if number_of_blocks is None:
            number_of_blocks = 2 ** depth - 1

        self.number_of_blocks = number_of_blocks
        self.number_of_nodes = number_of_blocks + 1
        self.depth = math.ceil(math.log2(self.number_of_nodes))
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.layers_per_block = layers_per_block
        self.n_hidden = n_hidden
        self.n_heads = n_heads
        self.dropout = dropout
        self.use_mlp = use_mlp
        self.scale_u_right = scale_u_right
        self.scale_u_left = scale_u_left
        self.train_depth0_ce_only = train_depth0_ce_only
        self.train_depth0_kl_only = train_depth0_kl_only
        self.discard_all_kl_loss = discard_all_kl_loss
        self.use_noise = use_noise
        self.noise_std = noise_std
        self.noise_schedule = noise_schedule
        self.kl_loss_scale = kl_loss_scale

        super().__init__(
            depth=self.depth,
            num_nodes=self.number_of_nodes,
            node_class=self._create_node,
        )
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            hidden_dim=n_hidden,
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, num_patches, n_hidden))
        self.drop = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(n_hidden)
        self.shared_cls_head = nn.Linear(n_hidden, num_classes, bias=False)
        self._configure_all_nodes()

    def _create_node(self, left_parent, index, depth, left_model=None, right_model=None):
        return ViT_M1_Node(
            left_parent=left_parent,
            index=index,
            depth=depth,
            number_of_nodes=self.number_of_nodes,
            layers_per_block=self.layers_per_block,
            n_hidden=self.n_hidden,
            tree_depth=self.depth,
            num_classes=self.num_classes,
            n_heads=self.n_heads,
            dropout=self.dropout,
            use_mlp=self.use_mlp,
            scale_u_right=self.scale_u_right,
            scale_u_left=self.scale_u_left,
            train_depth0_ce_only=self.train_depth0_ce_only,
            train_depth0_kl_only=self.train_depth0_kl_only,
            discard_all_kl_loss=self.discard_all_kl_loss,
            use_noise=self.use_noise,
            noise_std=self.noise_std,
            noise_schedule=self.noise_schedule,
            kl_loss_scale=self.kl_loss_scale,
        )

    def _configure_all_nodes(self):
        for node in self.nodes:
            if node is not None:
                node.configure_node(self.root)

    def reset_states(self):
        for node in self.nodes:
            if node is None:
                continue
            node.mean_activation = None
            node.sampled_activation = None

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def embed_images(self, images):
        h = self.patch_embed(images)              # [B, N, H]
        h = h + self.pos_emb[:, :h.size(1), :]
        h = self.emb_norm(self.drop(h))
        return h

    def forward_q(self, images, labels=None):
        self.reset_states()
        h = self.embed_images(images)
        active_nodes = [
            n for n in self.nodes
            if n is not None and n.left_model is not None
        ]
        all_results = []
        path_logits = {}
        for node in sorted(active_nodes, key=lambda n: -n.depth):
            left_in = h if node.input_type == "raw" else node.left_parent.sampled_activation
            node_results = node.forward_q(
                left_in,
                labels=labels,
                cls_head=self.shared_cls_head,
                num_classes=self.num_classes,
            )
            all_results.extend(node_results)
            for r in node_results:
                if r["logits"] is not None:
                    path = []
                    cur = r["node"]
                    while cur is not None:
                        path.append(cur.index)
                        cur = cur.left_parent
                    path = tuple(reversed(path))
                    path_logits[path] = r["logits"]
        local_losses = [
            r["local_loss"]
            for r in all_results
            if r["local_loss"] is not None
        ]
        total_loss = torch.stack(local_losses).sum() if local_losses else None
        return path_logits, total_loss

    @torch.no_grad()
    def forward_inference(self, images):
        path_logits, _ = self.forward_q(images, labels=None)
        return path_logits

    @torch.no_grad()
    def forward_sequential(self, images):
        x = self.embed_images(images)
        depth0_nodes = [n for n in self.nodes if n.depth == 0]
        depth0_nodes.sort(key=lambda n: n.index)
        for node in depth0_nodes:
            x = node.left_model(x)
            if node.has_output:
                z = node.ln_f(x)
                pooled = z.mean(dim=1)
                return self.shared_cls_head(pooled)
            else:
                x = node.rightfwd_model(x)
        raise RuntimeError("No output node found in sequential path.")

class ModelWrapper(nn.Module):
    def __init__(self, m1g):
        super().__init__()
        self.m1_graph = m1g
        for i, node in enumerate(m1g.nodes):
            if node is None:
                continue
            if getattr(node, "left_model", None) is not None:
                self.add_module(f"node_{i}_left", node.left_model)
            if getattr(node, "rightfwd_model", None) is not None:
                self.add_module(f"node_{i}_rightfwd", node.rightfwd_model)
            if getattr(node, "ln_f", None) is not None:
                self.add_module(f"node_{i}_ln_f", node.ln_f)
        self.patch_embed = m1g.patch_embed
        self.pos_emb = m1g.pos_emb
        self.drop = m1g.drop
        self.emb_norm = m1g.emb_norm
        self.shared_cls_head = m1g.shared_cls_head
        self.apply(m1g._init_weights)

    def forward(self, x, labels=None):
        return self.m1_graph.forward_q(x, labels=labels)

    def forward_inference(self, x):
        return self.m1_graph.forward_inference(x)

    def forward_sequential(self, x):
        return self.m1_graph.forward_sequential(x)
