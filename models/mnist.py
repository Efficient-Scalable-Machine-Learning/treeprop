import torch
import torch.nn as nn
import torch.nn.functional as F

from .m1graph import M1Graph, M1Node


class SigmoidFFN(nn.Module):
    """Fully connected neural network with sigmoid hidden activations."""

    def __init__(
        self,
        input_size: int = 784,
        output_size: int = 10,
        num_layers: int = 3,
        hidden_units: int = 100,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        layers = [
            nn.Linear(input_size, hidden_units),
            nn.Sigmoid(),
        ]

        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_units, hidden_units),
                nn.Sigmoid(),
            ])

        self.hidden_network = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_units, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden_network(x)
        return self.output_layer(x)


class SigmoidLayer(nn.Module):
    def __init__(self, in_dim, out_dim, apply_sigmoid):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.apply_sigmoid = apply_sigmoid
        self.W = nn.Parameter(torch.randn(in_dim, out_dim) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        logits = F.linear(x, self.W.t(), self.bias)
        act = torch.sigmoid(logits) if self.apply_sigmoid else None
        return logits, act


    def feedback(self, x):
        return F.linear(x, self.W.detach())


class SigmoidNode(M1Node):
    def __init__(
        self,
        left_parent,
        index,
        depth,
        n_visible=784,
        n_hidden=256,
        n_out=10,
        tree_depth=1,
        left_model=None,
        right_model=None,
        gaussian_temp=0.3,
        feedback_scale=1e-3,
    ):
        super().__init__(left_parent, index, depth, left_model, right_model)
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.tree_depth = tree_depth
        self.has_output = False
        self.input_type = "hidden"
        self.left_model = None
        self.right_model = None
        self.current_activation = None
        self.gaussian_temp = gaussian_temp
        self.feedback_scale = feedback_scale

    def _is_leftmost_path(self):
        return self.index == (2**self.depth)

    def configure_node(self, root_node):
        is_root = self.index == root_node.index
        is_leftmost = self._is_leftmost_path()
        if (
            self.right_parent is not None
            and self.right_parent.index == 2**self.tree_depth
        ):
            self.has_output = True
        else:
            self.has_output = False
        self.input_type = "raw" if is_leftmost else "hidden"
        if self.left_parent is not None or is_root:
            input_dim = self.n_visible if is_leftmost else self.n_hidden
            hidden_dim = self.n_hidden
            output_dim = self.n_out if self.has_output else self.n_hidden
            self.left_model = SigmoidLayer(input_dim, self.n_hidden, apply_sigmoid=True)
            if self.has_output:
                self.right_model = SigmoidLayer(self.n_hidden, self.n_out, apply_sigmoid=True)  # Classification uses the logits.
            else:
                self.right_model = SigmoidLayer(self.n_hidden, self.n_hidden, apply_sigmoid=True)

    def forward_q(self, left_input, labels=None):
        results = []
        if self.left_model is None:
            return results  # skip boundary nodes
        u_left, act_left = self.left_model(left_input)
        logits, _ = self.right_model(act_left)
        if labels is not None:  # Training
            if self.has_output:
                local_loss = F.cross_entropy(logits, labels)
                p_out = torch.softmax(logits, dim=1)
                y_onehot = F.one_hot(labels, num_classes=self.n_out).float()
                error_y = y_onehot - p_out     
                u_right = self.right_model.feedback(error_y)
            else:
                local_target = self.right_parent.current_activation
                local_loss = F.mse_loss(logits, local_target)
                error_signal = local_target - logits
                correction_signal = logits + self.feedback_scale * error_signal
                u_right = self.right_model.feedback(correction_signal)
            if self.gaussian_temp > 0.0:
                eta = torch.randn_like(u_left) * self.gaussian_temp
            else:
                eta = 0.
            activation = torch.sigmoid(u_left + u_right + eta)

        else:  # Inference
            local_loss = None
            activation = act_left

        self.current_activation = activation
        results.append(
            {
                "node": self,
                "logits": logits if self.has_output else None,
                "local_loss": local_loss,
                "activation": activation
            }
        )
        return results


class SigmoidGraph(M1Graph):
    def __init__(
        self,
        depth=1,
        n_visible=784,
        n_hidden=256,
        n_out=10,
        gaussian_temp=0.3,
        feedback_scale=1e-3,
    ):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.tree_depth = depth
        self.gaussian_temp = gaussian_temp
        self.feedback_scale = feedback_scale
        super().__init__(depth=depth, node_class=self._create_node)
        self._configure_all_nodes()

    def _create_node(
        self, left_parent, index, depth, left_model=None, right_model=None
    ):
        return SigmoidNode(
            left_parent=left_parent,
            index=index,
            depth=depth,
            n_visible=self.n_visible,
            n_hidden=self.n_hidden,
            n_out=self.n_out,
            tree_depth=self.tree_depth,
            left_model=left_model,
            right_model=right_model,
            gaussian_temp=self.gaussian_temp,
            feedback_scale= self.feedback_scale,
        )

    def _configure_all_nodes(self):
        for node in self.nodes:
            if node is not None:
                node.configure_node(self.root)

    def forward_q(self, x, labels=None):
        results = []
        active_nodes = [
            n for n in self.nodes if n is not None and n.left_model is not None
        ]
        path_logits = {}
        for node in sorted(
            active_nodes, key=lambda n: -n.depth
        ):  # Process nodes from high depth to low depth (parents first)
            if node.input_type == "raw":
                node_left_input = x
            else:
                node_left_input = node.left_parent.current_activation
            node_results = node.forward_q(node_left_input, labels=labels)
            results.extend(node_results)
        for r in results:
            if r["logits"] is not None:
                path = []
                cur = r["node"]
                while cur is not None:
                    path.append(cur.index)
                    cur = cur.left_parent
                path = list(reversed(path))
                path_logits[tuple(path)] = r["logits"].clone()
        local_losses = [r["local_loss"] for r in results if r["local_loss"] is not None]
        return path_logits, local_losses

    @torch.no_grad()
    def forward_inference(self, x):
        logits, _ = self.forward_q(x, labels=None)
        return logits

    def forward_sequential(self, x, depth=0):
        """Sequential inference using only nodes with depth=depth (default 0)."""
        for node in self.nodes:
            if node.depth == depth:
                logits, x = node.left_model(x)
                if node.has_output:
                    logits, _ = node.right_model(x)
                    return logits
                else:
                    x, _ = node.right_model(x)


class ModelWrapper(nn.Module):
    def __init__(self, m1g):
        super().__init__()
        self.m1_graph = m1g
        for i, node in enumerate(m1g.nodes):
            if node is None:
                continue
            if getattr(node, "left_model", None) is not None:
                self.add_module(f"node_{i}_left", node.left_model)
            if getattr(node, "right_model", None) is not None:
                self.add_module(f"node_{i}_right", node.right_model)

    def forward(self, x, labels=None):
        return self.m1_graph.forward_q(x, labels=labels)

    def forward_inference(self, x):
        return self.m1_graph.forward_inference(x)
