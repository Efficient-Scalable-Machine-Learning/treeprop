import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.mnist import SigmoidGraph, ModelWrapper


def load_mnist(batch_size):
    """Load grayscale MNIST with pixel values scaled to [0, 1]."""
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader


@torch.no_grad()
def compute_accuracy(model, loader, device, mode="hier"):
    model.eval()
    correct = {}
    total = 0
    for images, labels in loader:
        x = images.to(device).view(images.size(0), -1)
        labels = labels.to(device)
        if mode == "seq":
            outputs = {"sequential": model.m1_graph.forward_sequential(x)}
        elif mode == "hier":
            outputs = model.forward_inference(x)
        else:
            raise ValueError(f"Unknown evaluation mode: {mode}")
        for path, logits in outputs.items():
            correct[path] = correct.get(path, 0) + (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return {path: count / total for path, count in correct.items()}


def get_args():
    parser = argparse.ArgumentParser(description="TreeProp sigmoid network on MNIST")
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs"
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight_decay",type=float,default=0.01,help="Weight decay used by AdamW")
    parser.add_argument("--hidden_size", type=int, default=500, help="Number of hidden units")
    parser.add_argument("--depth", type=int, default=2, help="Depth of TreeProp tree")
    parser.add_argument("--gaussian_temp", type=float, default=0.0)
    parser.add_argument("--feedback_scale", "--flow_reg", dest="feedback_scale", type=float, default=1e-3, help="Scale of feedback correction")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--use_group", action="store_true")
    return parser.parse_args()



def train():
    args = get_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if args.wandb:
        import wandb
        mode = "treeprop"
        run_name = (f"{mode}_d{args.depth}_h{args.hidden_size}_seed{args.seed}")
        group_name = f"{mode}_d{args.depth}_h{args.hidden_size}" if args.use_group else None
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            entity=args.wandb_entity,
            config=vars(args),
            group=group_name,
        )
    train_loader, test_loader = load_mnist(args.batch_size)
    # Build graph
    m1_graph = SigmoidGraph(
        depth=args.depth,
        n_visible=784,
        n_hidden=args.hidden_size,
        n_out=10,
        gaussian_temp=args.gaussian_temp,
        feedback_scale=args.feedback_scale,
    )
    # Wrap in graph for optimizer
    model = ModelWrapper(m1_graph).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Training TreeProp sigmoid network (depth={args.depth})")
    # Print node configuration
    active_nodes = [
        n for n in m1_graph.nodes if n is not None and n.left_model is not None
    ]
    print(f"Active nodes: {[n.index for n in active_nodes]}")
    for node in active_nodes:
        w_left = tuple(node.left_model.W.shape)
        w_right = tuple(node.right_model.W.shape)
        print(
            f"  Node {node.index}: depth={node.depth}, input_type={node.input_type}, "
            f"has_output={node.has_output}, "
            f"W_left={w_left}, W_right={w_right}"
        )
    # Historical monitoring metric only; not a validation-selected estimate.
    best_seq_test_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = 0.0
        for batch, labels in train_loader:
            x = batch.to(device).view(batch.size(0), -1)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits, local_losses = model(x, labels)
            total_loss = torch.stack(local_losses).sum()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_meter += float(total_loss.item())
        n_batches = len(train_loader)
        train_accs = compute_accuracy(model, train_loader, device, mode="hier")
        test_accs = compute_accuracy(model, test_loader, device, mode="hier")
        seq_train_acc = compute_accuracy(model, train_loader, device, mode="seq")[
            "sequential"
        ]
        seq_test_acc = compute_accuracy(model, test_loader, device, mode="seq")[
            "sequential"
        ]

        print(
            f"Epoch {epoch:02d} | Loss {loss_meter/n_batches:.4f} "
        )

        for path, acc in train_accs.items():
            print(f"  Path {path} Train {100*acc:.2f}% Test {100*test_accs[path]:.2f}%")

        print(
            f"  Sequential Path: Train {100*seq_train_acc:.2f}% Test {100*seq_test_acc:.2f}%"
        )
        if seq_test_acc > best_seq_test_acc:
            best_seq_test_acc = seq_test_acc

        if args.wandb:
            log_dict = {
                "epoch": epoch,
                "train loss": loss_meter / n_batches,
                "seq_train_acc": seq_train_acc,
                "seq_test_acc": seq_test_acc,
                "best_seq_test_acc": best_seq_test_acc,
            }
            for path, acc in train_accs.items():
                log_dict[f"train_acc_path_{path}"] = acc
                log_dict[f"test_acc_path_{path}"] = test_accs[path]
            wandb.log(log_dict)
    if args.wandb:
        wandb.summary["best_seq_test_acc"] = best_seq_test_acc
        wandb.finish()


if __name__ == "__main__":
    train()
