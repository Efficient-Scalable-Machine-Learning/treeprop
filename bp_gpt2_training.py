import math
import os
import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import time
import torch.distributed as dist
import hydra
from omegaconf import DictConfig, OmegaConf
from models.gpt2 import GPT2TransformerLM
from utils import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
from data import load_wikitext103_dataset, collate_batch

# ===================== Evaluation =====================

@torch.no_grad()
def evaluate_lm(model, data_loader, device, vocab_size, ignore_index=-100):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits, loss = model(input_ids, labels=labels, ignore_index=ignore_index)
        B, T = labels.shape
        V = vocab_size
        logits_flat = logits.view(-1, V)
        labels_flat = labels.view(-1)
        loss_sum = F.cross_entropy(
            logits_flat,
            labels_flat,
            ignore_index=ignore_index,
            reduction="sum",
        )
        n_valid = (labels_flat != ignore_index).sum().item()
        total_loss += loss_sum.item()
        total_tokens += n_valid

    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid target tokens")
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return avg_loss, ppl


# ===================== Training =====================

@hydra.main(config_path="config", config_name="config", version_base=None)
def train(cfg: DictConfig):
    _seed = cfg.get("seed", 0)
    if _seed is not None and _seed >= 0:
        torch.manual_seed(_seed)
        torch.cuda.manual_seed_all(_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    # ---- optional DDP (one rank per GPU; activated when the srun wrapper sets WORLD_SIZE>1) ----
    ddp_world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = ddp_world > 1
    ddp_rank = int(os.environ.get("RANK", 0))
    if ddp:
        import sys as _sys
        _local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(_local)
        device = f"cuda:{_local}"
        dist.init_process_group("nccl")
        if ddp_rank != 0:
            _sys.stdout = open(os.devnull, "w")
        print(f"[ddp] world_size={ddp_world} (global batch = {ddp_world} x per-rank batch)", flush=True)

    use_wandb = bool(cfg.logging.wandb.use_wandb) and ddp_rank == 0
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg.logging.wandb.project,
            entity=cfg.logging.wandb.entity,
            tags=["bp_lm"],
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # ---- Data ----
    tokenizer, train_data, valid_data, test_data = load_wikitext103_dataset(
        block_size=cfg.data.block_size, data_dir=cfg.data.data_dir
    )

    if "debug_train_size" in cfg.data:
        N = cfg.data.debug_train_size
        if N is not None and N > 0:
            print(f"Debug mode: using only first {N} training samples")
            train_data = torch.utils.data.Subset(train_data, range(min(N, len(train_data))))
    NV = cfg.data.get("debug_val_size", None)
    if NV is not None and NV > 0:
        print(f"Debug mode: using only first {NV} validation samples")
        valid_data = torch.utils.data.Subset(valid_data, range(min(NV, len(valid_data))))

    vocab_size = len(tokenizer)
    print(f"Vocab size: {vocab_size}")

    if ddp:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_data, shuffle=True)
        train_loader = DataLoader(train_data, batch_size=cfg.training.batch_size,
                                  sampler=train_sampler, collate_fn=collate_batch)
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_data,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            collate_fn=collate_batch,
        )
    valid_loader = DataLoader(
        valid_data,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    # ---- Model ----
    model = GPT2TransformerLM(
        vocab_size=vocab_size,
        n_layers = cfg.model.num_layers,
        n_hidden=cfg.model.n_hidden,
        n_heads=cfg.model.n_heads,
        max_seq_len=cfg.data.block_size,
        dropout=cfg.model.dropout,
        use_mlp=cfg.model.use_mlp,
        tie_weights=cfg.model.weight_tying,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n===== Model Parameters =====")
    print(f"Total parameters: {num_params:,}")
    print(f"Trainable parameters: {num_trainable:,}\n")
    if use_wandb:
        wandb.log(
            {"Total Parameters": num_params, "Trainable Parameters": num_trainable}
        )

    # ---- Mixed precision setup ----
    # startswith: under DDP device is "cuda:<rank>"; `== "cuda"` silently disabled autocast per rank
    use_amp = cfg.training.mixed_precision in ("fp16", "bf16") and str(device).startswith("cuda")
    is_fp16 = use_amp and cfg.training.mixed_precision == "fp16"
    is_bf16 = use_amp and cfg.training.mixed_precision == "bf16"

    if is_fp16:
        amp_dtype = torch.float16
    elif is_bf16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    if is_fp16:
        scaler = torch.amp.GradScaler(enabled=True)
    else:
        scaler = None

    # ---- Optimizer & Scheduler ----
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    epochs = cfg.training.epochs
    grad_accum = int(cfg.training.gradient_accumulation_steps)
    if grad_accum < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs

    if cfg.training.use_scheduler:
        if cfg.training.scheduler_type == "linear":
            # Ratio-based warmup
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(total_steps * cfg.training.warmup_ratio),
                num_training_steps=total_steps,
            )
        elif cfg.training.scheduler_type == "cosine":
            raise NotImplementedError("Cosine scheduler not implemented yet.")
        elif cfg.training.scheduler_type == "constant_with_warmup":
            scheduler = get_constant_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(total_steps * cfg.training.warmup_ratio),
            )
        elif cfg.training.scheduler_type == "one_sqrt":
            # 1-sqrt cooldown shape (Haegele et al. 2024): fast initial drop, gentle tail
            _ws = int(total_steps * cfg.training.warmup_ratio)
            def _one_sqrt(step):
                if step < _ws:
                    return step / max(1, _ws)
                den = max(1, total_steps - _ws)
                return max(0.0, 1.0 - math.sqrt(min(1.0, (step - _ws) / den)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _one_sqrt)
        else:
            raise ValueError(f"Unknown scheduler type: {cfg.training.scheduler_type}")
    else:
        scheduler = None

    # ---- Training loop ----
    best_metric = float("inf")
    start_epoch = 0
    if cfg.training.get("pretrained_path"):
        ckpt = torch.load(cfg.training.pretrained_path, map_location="cpu")
        (model.module if hasattr(model, "module") else model).load_state_dict(ckpt)
        del ckpt
        torch.cuda.empty_cache()
        print(f"Loaded pretrained checkpoint from {cfg.training.pretrained_path}")
    auto_resume = cfg.training.get("auto_resume", False)
    if auto_resume:
        checkpoint_dir = cfg.training.checkpoint_dir          # stable across restarts
    else:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        if ddp:
            stamp = [timestamp if ddp_rank == 0 else None]
            dist.broadcast_object_list(stamp, src=0)
            timestamp = stamp[0]
        checkpoint_dir = os.path.join(cfg.training.checkpoint_dir, timestamp)
    best_path = f"{checkpoint_dir}/baseline_best_model.pt"
    resume_path = f"{checkpoint_dir}/resume.pt"
    os.makedirs(checkpoint_dir, exist_ok=True)
    if use_wandb:
        wandb.config.update({"checkpoint_dir": checkpoint_dir})

    if auto_resume and os.path.exists(resume_path):
        # map to CPU: a GPU-mapped rk keeps model+optimizer copies resident for the whole run
        rk = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(rk["model"])
        optimizer.load_state_dict(rk["optimizer"])
        if scheduler is not None and rk.get("scheduler") is not None:
            scheduler.load_state_dict(rk["scheduler"])
        start_epoch = rk["epoch"] + 1
        best_metric = rk["best_metric"]
        del rk
        torch.cuda.empty_cache()
        print(f"[auto_resume] resumed from {resume_path}: start_epoch={start_epoch}, best_metric={best_metric:.4f}")
    model.train()
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        ddp_model = DDP(model, device_ids=[int(os.environ.get("LOCAL_RANK", 0))])
    else:
        ddp_model = model
    _tot_p = sum(p.numel() for p in model.parameters())
    _emb_p = sum(p.numel() for n, p in model.named_parameters()
                 if ("tok_emb" in n) or ("pos_emb" in n) or ("lm_head" in n))
    print(f"[params] total={_tot_p} nonemb={_tot_p - _emb_p} "
          f"conv6ND_flops_per_token={6 * (_tot_p - _emb_p):.3e}", flush=True)
    _flops_step = None
    _rng_cpu = None
    _rng_cuda = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        _pb0 = next(iter(train_loader))
        _pi = _pb0["input_ids"].to(device)
        _pl = _pb0["labels"].to(device)
        _rng_cpu = torch.get_rng_state()
        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        with FlopCounterMode(display=False) as _fcm:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, _floss = model(_pi, labels=_pl)
            torch.autograd.grad(_floss, [p for p in model.parameters() if p.requires_grad],
                                allow_unused=True)
        _flops_step = int(_fcm.get_total_flops())
        print(f"[flops] measured_per_step={_flops_step:.3e} (fwd+bwd, {_pi.numel()} "
              f"tokens/step/rank, per_token={_flops_step / max(1, _pi.numel()):.3e})", flush=True)
    except Exception as _fe:
        print(f"[flops] measurement unavailable: {type(_fe).__name__}: {_fe}", flush=True)
    finally:
        if _rng_cpu is not None:
            torch.set_rng_state(_rng_cpu)
        if _rng_cuda is not None:
            torch.cuda.set_rng_state_all(_rng_cuda)
    _world = dist.get_world_size() if ddp else 1
    _metrics_path = os.path.join(checkpoint_dir, "metrics.jsonl")
    def _mwrite(rec):
        if ddp_rank != 0:
            return
        try:
            import json as _json
            with open(_metrics_path, "a") as _mf:
                _mf.write(_json.dumps(rec, default=float) + "\n")
        except Exception as _me:
            print(f"[metrics] write failed: {type(_me).__name__}: {_me}", flush=True)
    _mwrite({"type": "meta", "params_total": _tot_p, "params_nonemb": _tot_p - _emb_p,
             "flops_per_step": _flops_step, "world": _world,
             "n_hidden": int(cfg.model.n_hidden), "n_heads": int(cfg.model.n_heads),
             "n_layers": int(cfg.model.num_layers),
             "lr": float(cfg.training.lr), "epochs": int(epochs),
             "batch_size": int(cfg.training.batch_size), "block_size": int(cfg.data.block_size),
             "seed": int(cfg.get("seed", -1)),
             "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
             "torch": torch.__version__})
    _run_t0 = time.time()
    _steps_done = 0
    _tok_cum = 0
    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        _ep_t0 = time.time()
        _tok_ep = 0
        _gn_sum, _gn_cnt = 0.0, 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        total_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}",disable=ddp_rank != 0 or use_wandb)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp
            ):
                logits, loss = ddp_model(input_ids, labels=labels)
                accum_size = min(grad_accum, len(train_loader) - (step // grad_accum) * grad_accum)
                loss = loss / accum_size

            if is_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0 or step + 1 == len(train_loader):
                if is_fp16:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.training.clip_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    _gn = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.training.clip_grad_norm
                    )
                    if torch.isfinite(_gn):
                        _gn_sum += float(_gn)
                        _gn_cnt += 1
                    optimizer.step()

                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item() * accum_size
            _steps_done += 1
            _tok_ep += input_ids.numel()
            _tok_cum += input_ids.numel()
            avg_iter_loss = total_loss / (step + 1)
            pbar.set_postfix(loss=f"{avg_iter_loss:.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train loss: {avg_loss:.4f}")

        # ---- Evaluation ----
        val_loss, val_ppl = evaluate_lm(
            model, valid_loader, device, vocab_size=vocab_size
        )
        test_loss, test_ppl = evaluate_lm(
            model, test_loader, device, vocab_size=vocab_size
        )

        print(f"Validation loss: {val_loss:.4f} | Val ppl: {val_ppl:.2f}")
        print(f"Test loss: {test_loss:.4f} | Test ppl: {test_ppl:.2f}")
        _ep_dt = max(1e-9, time.time() - _ep_t0)
        _tline = (f"[time] epoch={epoch+1} ep_secs={_ep_dt:.1f} seg_secs={time.time()-_run_t0:.1f} "
                  f"tok_per_sec_rank={_tok_ep/_ep_dt:.0f} world={_world}")
        if _flops_step:
            _tline += (f" ep_pflops={_flops_step*(_tok_ep/max(1,_pi.numel()))*_world/1e15:.3f} "
                       f"seg_pflops={_flops_step*_steps_done*_world/1e15:.3f}")
        print(_tline, flush=True)
        _peak_alloc = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _peak_res = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
        print(f"[mem] epoch={epoch+1} peak_alloc_gb={_peak_alloc:.2f} peak_reserved_gb={_peak_res:.2f} "
              f"grad_norm_mean={_gn_sum/max(1,_gn_cnt):.4e}", flush=True)
        _mwrite({"type": "epoch", "epoch": int(epoch + 1), "train_loss": float(avg_loss),
                 "val_loss": float(val_loss), "val_ppl": float(val_ppl),
                 "test_loss": float(test_loss), "test_ppl": float(test_ppl),
                 "lr": float(optimizer.param_groups[0]["lr"]),
                 "ep_secs": _ep_dt, "seg_secs": time.time() - _run_t0,
                 "tokens": int(_tok_ep), "tokens_cum": int(_tok_cum),
                 "steps_cum": int(_steps_done), "world": _world,
                 "tok_per_sec": _tok_ep * _world / _ep_dt,
                 "grad_norm_mean": _gn_sum / max(1, _gn_cnt),
                 "peak_alloc_gb": _peak_alloc, "peak_reserved_gb": _peak_res,
                 "ep_flops": (_flops_step * (_tok_ep / max(1, _pi.numel())) * _world
                              if _flops_step else None)})

        # ---- Save best ----
        if cfg.training.save_best and val_loss < best_metric:
            best_metric = val_loss
            if ddp_rank == 0:
                torch.save(model.state_dict(), best_path)
            print(f"Saved new best model to {best_path}")
        if auto_resume and ddp_rank == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "epoch": epoch, "best_metric": best_metric}, resume_path)

        if use_wandb:
            wandb.log(
                {
                    "Train Loss": avg_loss,
                    "Validation Loss": val_loss,
                    "Validation PPL": val_ppl,
                    "Test Loss": test_loss,
                    "Test PPL": test_ppl,
                    "Epoch": epoch + 1,
                }
            )

        model.train()

    # ---- Final eval on best model ----

    if ddp:
        dist.barrier()
    if cfg.training.load_best_model and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        print("Loaded best model checkpoint for final eval.")
    else:
        print("Best model checkpoint not found. Using the last checkpoint.")
    _fv_loss, _fv_ppl = evaluate_lm(model, valid_loader, device, vocab_size=vocab_size)
    _ft_loss, _ft_ppl = evaluate_lm(model, test_loader, device, vocab_size=vocab_size)
    print("\n=== Final (Best Model) ===")
    print(f"Best Validation loss: {_fv_loss:.4f} | ppl: {_fv_ppl:.2f}")
    print(f"Best Test loss: {_ft_loss:.4f} | ppl: {_ft_ppl:.2f}")
    _mwrite({"type": "final", "best_val_loss": float(_fv_loss), "best_val_ppl": float(_fv_ppl),
             "best_test_loss": float(_ft_loss), "best_test_ppl": float(_ft_ppl)})

    if use_wandb:
        wandb.log({"Final Validation PPL": _fv_ppl, "Final Test PPL": _ft_ppl})
        wandb.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
