import os
import math
import datetime

import torch
from torch.optim import AdamW

from models.vit.treeprop import ViT_M1Graph, ModelWrapper
from utils import parse_option, set_loaders, correct_topk, set_seed


@torch.no_grad()
def evaluate_paths(model, data_loader, device, topk=1):
    model.eval()
    path_top1_correct = {}
    path_topk_correct = {}
    path_total = {}
    seq_top1_correct = 0
    seq_topk_correct = 0
    seq_total = 0
    for images, labels in data_loader:
        if isinstance(images, list):
            images = images[0]
        images = images.to(device)
        labels = labels.to(device)
        seq_logits = model.forward_sequential(images)
        seq_top1_correct += correct_topk(seq_logits, labels, k=1)
        seq_topk_correct += correct_topk(seq_logits, labels, k=topk)
        seq_total += labels.size(0)
        path_logits = model.forward_inference(images)
        for path, logits in path_logits.items():
            path_top1_correct[path] = path_top1_correct.get(path, 0) + correct_topk(logits, labels, k=1)
            path_topk_correct[path] = path_topk_correct.get(path, 0) + correct_topk(logits, labels, k=topk)
            path_total[path] = path_total.get(path, 0) + labels.size(0)
    results = {
        "sequential": {
            "top1": 100.0 * seq_top1_correct / seq_total,
            f"top{topk}": 100.0 * seq_topk_correct / seq_total,
        }
    }
    for path in path_top1_correct:
        results[path] = {
            "top1": 100.0 * path_top1_correct[path] / path_total[path],
            f"top{topk}": 100.0 * path_topk_correct[path] / path_total[path],
        }
    return results


def train():
    args = parse_option()
    set_seed(args.seed)
    if args.num_transformer_layers % 2 == 0:
        print(
            f"Requested num_transformer_layers={args.num_transformer_layers} gives "
            f"num_nodes={args.num_transformer_layers+1}, which is odd."
        )
        print(
            "Current implementation supports only even num_nodes. "
            f"Using {args.num_transformer_layers-1} blocks + output head instead."
        )
        args.num_transformer_layers = args.num_transformer_layers - 1
    args.depth = math.ceil(math.log2(args.num_transformer_layers + 1))
    args.num_nodes = args.num_transformer_layers + 1
    loaders = set_loaders(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("Device:", device)
    if torch.cuda.is_available():
        print("CUDA device count:", torch.cuda.device_count())
        print("Current CUDA device:", torch.cuda.current_device())
        print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    img_size = 64 if args.data == "tiny_imagenet" else 32
    if args.wandb:
        import wandb
        tags = [
            "treeprop_vit",
            f"top{args.topk}_checkpoint",
            "sampling_with_fixed_variance_1_in_kl_loss",
        ] + args.wandb_tags
        tags = list(dict.fromkeys(tags))
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            tags=tags,
            group=f"treeprop_vit_{args.data}_n{args.num_transformer_layers}_baseline",
            name=f"seed{args.seed}",
        )
    m1_graph = ViT_M1Graph(
        depth=args.depth,
        img_size=img_size,
        patch_size=args.patch_size,
        num_classes=args.num_class,
        number_of_blocks=args.num_transformer_layers,
        layers_per_block=1,
        n_hidden=args.E,
        n_heads=args.H,
        dropout=args.dropout,
        use_mlp=True,
        scale_u_right=args.scale_u_right,
        scale_u_left=args.scale_u_left,
        train_depth0_ce_only=args.train_depth0_ce_only,
        train_depth0_kl_only=args.train_depth0_kl_only,
        discard_all_kl_loss=args.discard_all_kl_loss,
        use_noise=args.use_noise,
        noise_std=args.noise_std,
        noise_schedule=args.noise_schedule,
        kl_loss_scale=args.kl_loss_scale,
    )
    model = ModelWrapper(m1_graph).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    alpha_tag = str(args.scale_u_left).replace(".", "p")
    beta_tag = str(args.scale_u_right).replace(".", "p")
    process_id = os.getpid()

    checkpoint_dir = "checkpoint/treeprop"
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_model_path = os.path.join(
        checkpoint_dir,
        f"treeprop_vit_{args.data}_"
        f"depth{args.depth}_"
        f"layers{args.num_transformer_layers}_"
        f"E{args.E}_H{args.H}_"
        f"lr{args.lr}_bsz{args.batch_size}_"
        f"top{args.topk}_"
        f"alpha{alpha_tag}_beta{beta_tag}_"
        f"seed{args.seed}_"
        f"pid{process_id}_"
        f"{timestamp}.pt"
    )
    if args.wandb:
        wandb.config.update({
            "total_params": total_params,
            "checkpoint_path": best_model_path,
            "checkpoint_metric": f"sequential_top{args.topk}",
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
            _, loss = model(images, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        train_accs = evaluate_paths(model, loaders["train"], device, topk=args.topk)
        valid_accs = evaluate_paths(model, loaders["valid"], device, topk=args.topk)
        test_accs  = evaluate_paths(model, loaders["test"],  device, topk=args.topk)  # monitoring only
        current_valid = valid_accs["sequential"][f"top{args.topk}"]
        if current_valid > best_valid_acc:
            best_valid_acc = current_valid
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    f"best_valid_top{args.topk}": best_valid_acc,
                    "best_valid_acc": best_valid_acc,
                    "checkpoint_metric": f"sequential_top{args.topk}",
                    "args": vars(args),
                },
                best_model_path,
            )
            if args.wandb:
                wandb.summary[f"best_valid_top{args.topk}"] = best_valid_acc
                wandb.summary["best_epoch"] = best_epoch
                wandb.summary["checkpoint_path"] = best_model_path
                wandb.summary["checkpoint_metric"] = f"sequential_top{args.topk}"
            print(
                f"New best model: epoch={best_epoch}, "
                f"sequential_valid_top{args.topk}={best_valid_acc:.2f}%"
            )
        print(f"\nEpoch {epoch + 1} Train loss: {total_loss / len(loaders['train']):.4f}")
        print(f"Checkpoint metric: sequential_valid_top{args.topk}")
        print(f"Best sequential_valid_top{args.topk}: {best_valid_acc:.2f}%")
        print("Train accuracies:")
        for path, accs in train_accs.items():
            if args.topk == 1:
                print(f"  {path}: top1={accs['top1']:.2f}%")
            else:
                print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
        print("Valid accuracies:")
        for path, accs in valid_accs.items():
            if args.topk == 1:
                print(f"  {path}: top1={accs['top1']:.2f}%")
            else:
                print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
        print("Test accuracies (monitoring only):")
        for path, accs in test_accs.items():
            if args.topk == 1:
                print(f"  {path}: top1={accs['top1']:.2f}%")
            else:
                print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
        if args.wandb:
            log_dict = {
                "epoch": epoch + 1,
                "train_loss": total_loss / len(loaders["train"]),
                "lr": optimizer.param_groups[0]["lr"],
                "best_valid_acc": best_valid_acc,
                f"best_valid_top{args.topk}_acc": best_valid_acc,
            }
            for path, accs in train_accs.items():
                log_dict[f"train/{path}/top1_acc"] = accs["top1"]
                if args.topk != 1:
                    log_dict[f"train/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
            for path, accs in valid_accs.items():
                log_dict[f"valid/{path}/top1_acc"] = accs["top1"]
                if args.topk != 1:
                    log_dict[f"valid/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
            for path, accs in test_accs.items():
                log_dict[f"test/{path}/top1_acc"] = accs["top1"]
                if args.topk != 1:
                    log_dict[f"test/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
            wandb.log(log_dict)
    print(f"\nBest model: epoch={best_epoch}, sequential_valid_top{args.topk}={best_valid_acc:.2f}%")
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    best_train_accs = evaluate_paths(model, loaders["train"], device, topk=args.topk)
    best_valid_accs = evaluate_paths(model, loaders["valid"], device, topk=args.topk)
    best_test_accs  = evaluate_paths(model, loaders["test"],  device, topk=args.topk)
    print("\n" + "=" * 60)
    print("BEST CHECKPOINT RESULTS")
    print("=" * 60)
    print(f"Best epoch: {ckpt['epoch']}")
    print(f"Checkpoint metric: Top-{args.topk}")
    print(
        f"Best valid Top-{args.topk}: "
        f"{ckpt.get(f'best_valid_top{args.topk}', ckpt['best_valid_acc']):.2f}%"
    )
    print(f"Checkpoint: {best_model_path}")
    print("\nTrain accuracies:")
    for path, accs in best_train_accs.items():
        if args.topk == 1:
            print(f"  {path}: top1={accs['top1']:.2f}%")
        else:
            print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
    print("\nValid accuracies:")
    for path, accs in best_valid_accs.items():
        if args.topk == 1:
            print(f"  {path}: top1={accs['top1']:.2f}%")
        else:
            print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
    print("\nTest accuracies:")
    for path, accs in best_test_accs.items():
        if args.topk == 1:
            print(f"  {path}: top1={accs['top1']:.2f}%")
        else:
            print(f"  {path}: top1={accs['top1']:.2f}%, top{args.topk}={accs[f'top{args.topk}']:.2f}%")
    if args.wandb:
        for path, accs in best_train_accs.items():
            wandb.summary[f"final_train/{path}/top1_acc"] = accs["top1"]
            if args.topk != 1:
                wandb.summary[f"final_train/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
        for path, accs in best_valid_accs.items():
            wandb.summary[f"final_valid/{path}/top1_acc"] = accs["top1"]
            if args.topk != 1:
                wandb.summary[f"final_valid/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
        for path, accs in best_test_accs.items():
            wandb.summary[f"final_test/{path}/top1_acc"] = accs["top1"]
            if args.topk != 1:
                wandb.summary[f"final_test/{path}/top{args.topk}_acc"] = accs[f"top{args.topk}"]
        wandb.finish()


if __name__ == "__main__":
    train()
