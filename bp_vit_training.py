import os
import datetime
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from models.vit.backbone import NormalViT
from utils import parse_option, set_loaders, correct_topk, set_seed


@torch.no_grad()
def evaluate(model, loader, device, topk=1):
    model.eval()
    top1_correct = 0
    topk_correct = 0
    total = 0
    for images, labels in loader:
        if isinstance(images, list):
            images = images[0]
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        top1_correct += correct_topk(logits, labels, k=1)
        topk_correct += correct_topk(logits, labels, k=topk)
        total += labels.size(0)
    return {
        "top1": 100.0 * top1_correct / total,
        f"top{topk}": 100.0 * topk_correct / total,
    }


def train():
    args = parse_option()
    set_seed(args.seed)
    loaders = set_loaders(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = 64 if args.data == "tiny_imagenet" else 32
    if args.wandb:
        import wandb
        tags = ["bp_vit"] + args.wandb_tags
        tags = list(dict.fromkeys(tags))
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            tags=tags,
            group=f"bp_vit_{args.data}_n{args.num_transformer_layers}_baseline",
            name=f"seed{args.seed}",
        )
    model = NormalViT(
        img_size=img_size,
        patch_size=args.patch_size,
        num_classes=args.num_class,
        n_layers=args.num_transformer_layers,
        hidden_dim=args.E,
        n_heads=args.H,
        dropout=args.dropout,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Device: {device}")
    print(f"Normal ViT layers: {args.num_transformer_layers}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = "checkpoint/bp"
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(
        checkpoint_dir,
        f"bp_vit_{args.data}_"
        f"layers{args.num_transformer_layers}_"
        f"E{args.E}_H{args.H}_"
        f"lr{args.lr}_bsz{args.batch_size}_"
        f"seed{args.seed}_"
        f"{timestamp}.pt"
    )
    if args.wandb:
        wandb.config.update({
            "total_params": total_params,
            "checkpoint_path": best_model_path,
        })
    best_valid_acc = -1.0
    best_epoch = -1

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for images, labels in loaders["train"]:
            if isinstance(images, list):
                images = images[0]
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        train_accs = evaluate(model, loaders["train"], device, topk=args.topk)
        valid_accs = evaluate(model, loaders["valid"], device, topk=args.topk)
        test_accs  = evaluate(model, loaders["test"],  device, topk=args.topk)  # monitoring only, not used for selection
        train_acc = train_accs[f"top{args.topk}"]
        valid_acc = valid_accs[f"top{args.topk}"]
        test_acc  = test_accs[f"top{args.topk}"]

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_epoch = epoch + 1
            print(
                f"New best model: epoch={best_epoch}, "
                f"valid_top{args.topk}={best_valid_acc:.2f}%"
            )
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    f"best_valid_top{args.topk}": best_valid_acc,
                    "best_valid_acc": best_valid_acc,
                    "args": vars(args),
                },
                best_model_path,
            )
            if args.wandb:
                wandb.summary[f"best_valid_top{args.topk}"] = best_valid_acc
                wandb.summary["best_epoch"] = best_epoch
                wandb.summary["checkpoint_path"] = best_model_path

        print(
            f"Epoch {epoch+1}: "
            f"loss={total_loss / len(loaders['train']):.4f}, "
            f"train_top1={train_accs['top1']:.2f}%, "
            f"train_top{args.topk}={train_acc:.2f}%, "
            f"valid_top1={valid_accs['top1']:.2f}%, "
            f"valid_top{args.topk}={valid_acc:.2f}%, "
            f"test_top1={test_accs['top1']:.2f}%, "
            f"test_top{args.topk}={test_acc:.2f}% (monitoring only), "
            f"best_valid_top{args.topk}={best_valid_acc:.2f}%"
        )
        if args.wandb:
            log_dict = {
                "epoch": epoch + 1,
                "train_loss": total_loss / len(loaders["train"]),
                "lr": optimizer.param_groups[0]["lr"],
                "train/top1_acc": train_accs["top1"],
                "valid/top1_acc": valid_accs["top1"],
                "test/top1_acc": test_accs["top1"],
                "best_valid_acc": best_valid_acc,
            }
            if args.topk != 1:
                log_dict[f"train/top{args.topk}_acc"] = train_acc
                log_dict[f"valid/top{args.topk}_acc"] = valid_acc
                log_dict[f"test/top{args.topk}_acc"] = test_acc
                log_dict[f"best_valid_top{args.topk}_acc"] = best_valid_acc
            wandb.log(log_dict)

    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    best_train_accs = evaluate(model, loaders["train"], device, topk=args.topk)
    best_valid_accs = evaluate(model, loaders["valid"], device, topk=args.topk)
    best_test_accs  = evaluate(model, loaders["test"],  device, topk=args.topk)

    print("\n" + "=" * 60)
    print("BEST CHECKPOINT RESULTS")
    print("=" * 60)
    print(f"Best epoch: {ckpt['epoch']}")
    print(f"Checkpoint metric: Top-{args.topk}")
    print(f"Train Top-1: {best_train_accs['top1']:.2f}%")
    print(f"Valid Top-1: {best_valid_accs['top1']:.2f}%")
    print(f"Test  Top-1: {best_test_accs['top1']:.2f}%")
    print(f"Checkpoint: {best_model_path}")

    if args.wandb:
        wandb.summary["final_best_train_acc_top1"] = best_train_accs["top1"]
        wandb.summary["final_best_valid_acc_top1"] = best_valid_accs["top1"]
        wandb.summary["final_best_test_acc_top1"]  = best_test_accs["top1"]
        if args.topk != 1:
            wandb.summary[f"final_best_train_acc_top{args.topk}"] = best_train_accs[f"top{args.topk}"]
            wandb.summary[f"final_best_valid_acc_top{args.topk}"] = best_valid_accs[f"top{args.topk}"]
            wandb.summary[f"final_best_test_acc_top{args.topk}"] = best_test_accs[f"top{args.topk}"]
        else:
            wandb.summary["final_best_train_acc"] = best_train_accs["top1"]
            wandb.summary["final_best_valid_acc"] = best_valid_accs["top1"]
            wandb.summary["final_best_test_acc"] = best_test_accs["top1"]


if __name__ == "__main__":
    train()