import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from models.mnist import SigmoidFFN
from pathlib import Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_mnist(
    batch_size: int = 32,
    subset: bool = False,
    subset_size: int = 1000,
) -> tuple[DataLoader, DataLoader]:
    """Load original grayscale MNIST with pixel values scaled to [0, 1]."""

    transform = transforms.ToTensor()

    if subset:
        full_dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform,
        )

        indices = np.arange(len(full_dataset))
        train_indices, val_indices = train_test_split(
            indices,
            train_size=subset_size,
            test_size=min(1000, len(indices) - subset_size),
            stratify=full_dataset.targets.numpy(),
            random_state=42,
        )

        train_dataset = Subset(full_dataset, train_indices)
        test_dataset = Subset(full_dataset, val_indices)
    else:
        train_dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.MNIST(
            root="./data",
            train=False,
            download=True,
            transform=transform,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader


def calculate_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == labels).float().mean().item()


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.view(images.size(0), -1).to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += labels.size(0)

    return (
        total_loss / total_examples,
        total_correct / total_examples,
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    if args.wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_run_name or None,
            group=args.wandb_group or None,
            config={
                "batch_size": args.batch_size,
                "seed": args.seed,
                "n_epochs": args.epochs,
                "num_layers": args.num_layers,
                "hidden_units": args.hidden_units,
                "learning_rate": args.lr,
                "subset": args.subset,
                "subset_size": args.subset_size,
                "activation": "sigmoid",
                "dataset": "MNIST",
                "binarized": False,
            },
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = load_mnist(
        batch_size=args.batch_size,
        subset=args.subset,
        subset_size=args.subset_size,
    )

    model = SigmoidFFN(
        input_size=784,
        output_size=10,
        num_layers=args.num_layers,
        hidden_units=args.hidden_units,
    ).to(device)

    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Total parameters: {num_parameters:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for images, labels in train_loader:
            images = images.view(images.size(0), -1).to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += labels.size(0)

        train_loss = total_loss / total_examples
        train_accuracy = total_correct / total_examples

        test_loss, test_accuracy = evaluate(
            model=model,
            data_loader=test_loader,
            criterion=criterion,
            device=device,
        )

        if args.wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "test_loss": test_loss,
                    "test_accuracy": test_accuracy,
                },
                step=epoch,
            )

        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            print(
                f"Epoch [{epoch:03d}/{args.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Accuracy: {train_accuracy:.4f} "
                f"Test Loss: {test_loss:.4f} "
                f"Test Accuracy: {test_accuracy:.4f}"
            )

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "num_layers": args.num_layers,
                "hidden_units": args.hidden_units,
                "test_accuracy": test_accuracy,
            },
            save_path,
        )
        print(f"Saved model to: {save_path}")

    if args.wandb:
        wandb.summary["final_test_accuracy"] = test_accuracy
        wandb.summary["num_parameters"] = num_parameters
        wandb.finish()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a sigmoid feedforward network on original grayscale MNIST."
    )

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", "--n_epochs", dest="epochs", type=int, default=100)
    parser.add_argument(
        "--num_layers",
        type=int,
        default=3,
        help="Total number of sigmoid hidden layers.",
    )
    parser.add_argument("--hidden_units", type=int, default=100)
    parser.add_argument("--lr", "--learning_rate", dest="lr", type=float, default=1e-3)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Train on a smaller stratified subset.",
    )
    parser.add_argument("--subset_size", type=int, default=1000)
    parser.add_argument(
        "--save_path",
        type=str,
        default="",
        help="Optional path for saving the trained model.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Optional Weights & Biases entity/team.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="",
        help="Optional Weights & Biases run name.",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default="",
        help="Optional Weights & Biases run group.",
    )
    parser.add_argument(
    "--weight_decay",
    type=float,
    default=0.01,
    help="Weight decay used by AdamW.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(get_args())