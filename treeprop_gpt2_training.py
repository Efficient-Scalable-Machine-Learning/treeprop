import contextlib
import datetime
import math
import os
import time

import hydra
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.gpt2 import GPT2Block
from models.treeprop import GPT2_M1Graph, ModelWrapper
from utils import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup
from data import load_wikitext103_dataset, collate_batch

def evaluate_lm_paths(model, data_loader, device, vocab_size, ignore_index=-100):
    model.eval()
    path_losses = {}
    seq_loss_sum, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            n_valid = (labels != ignore_index).sum().item()
            total_tokens += n_valid
            seq_logits = model.forward_sequential(input_ids)
            _g = model.m1_graph if hasattr(model, "m1_graph") else model
            for _lvl in range(1, _g.depth):
                _ll = _g.forward_sequential_level(input_ids, _lvl)
                if _ll is not None:
                    _l = F.cross_entropy(_ll.view(-1, _ll.size(-1)), labels.view(-1),
                                         ignore_index=ignore_index, reduction="sum")
                    _k = f"seq_lvl{_lvl}"
                    path_losses[_k] = path_losses.get(_k, 0) + _l.item()
            V = seq_logits.size(-1)
            seq_loss = F.cross_entropy(
                seq_logits.view(-1, vocab_size),
                labels.view(-1),
                ignore_index=ignore_index,
                reduction="sum",
            )
            seq_loss_sum += seq_loss.item()
            path_logits = model.forward_inference(input_ids)
            for path, logits in path_logits.items():
                V = logits.size(-1)
                loss = F.cross_entropy(
                    logits.view(-1, V),
                    labels.view(-1),
                    ignore_index=ignore_index,
                    reduction="sum",
                )
                path_losses[path] = path_losses.get(path, 0) + loss.item()

    # compute perplexities
    results = {}
    for path in path_losses:
        avg = path_losses[path] / total_tokens
        results[path] = {
            "loss": avg,
            "ppl": math.exp(avg)
        }
    avg_seq = seq_loss_sum / total_tokens
    results["sequential"] = {
        "loss": avg_seq,
        "ppl": math.exp(avg_seq)
    }
    return results


@hydra.main(config_path="config", config_name="config", version_base=None)
def train(cfg: DictConfig):
    if cfg.training.train_depth0_kl_only:
        print("WARNING: train_depth0_kl_only=True => cannot discard KL losses from depth=0 nodes")
        cfg.training.discard_all_kl_loss = False
    _seed = cfg.get("seed", 0)
    if _seed is not None and _seed >= 0:          # seed<0 => unseeded (original nondeterministic behavior)
        torch.manual_seed(_seed)
        torch.cuda.manual_seed_all(_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
            _sys.stdout = open(os.devnull, "w")   # rank-0-only logs; eval runs on all ranks for consistent control flow
        print(f"[ddp] world_size={ddp_world} (global batch = {ddp_world} x per-rank batch)", flush=True)
    use_wandb = bool(cfg.logging.wandb.use_wandb) and ddp_rank == 0
    if use_wandb:
        import wandb
        wandb.init(project=cfg.logging.wandb.project,
                   entity=cfg.logging.wandb.entity,
                   config=OmegaConf.to_container(cfg, resolve=True))
    tokenizer, train_data, valid_data ,test_data= load_wikitext103_dataset(block_size=cfg.data.block_size, data_dir=cfg.data.data_dir)
    if "debug_train_size" in cfg.data:
        N = cfg.data.debug_train_size
        if N is not None and N > 0:
            print(f"Debug mode: using only first {N} training samples")
            train_data = torch.utils.data.Subset(train_data, range(min(N, len(train_data))))
    NV = cfg.data.get("debug_val_size", None)
    if NV is not None and NV > 0:
        print(f"Debug mode: using only first {NV} validation samples")
        valid_data = torch.utils.data.Subset(valid_data, range(min(NV, len(valid_data))))
    # exact layer-count knobs: num_transformer_layers/blocks_per_layer are the
    # command-line names; num_layers/layers_per_block the internal ones. YAML `None`
    # strings are coerced (OmegaConf yields the literal string for unquoted None).
    _nl = cfg.model.get("num_transformer_layers", None)
    if _nl in (None, "None", "null"):
        _nl = cfg.model.get("num_layers", None)
    _nl = None if _nl in (None, "None", "null") else int(_nl)
    _lpb = cfg.model.get("blocks_per_layer", None)
    _lpb = cfg.model.layers_per_block if _lpb in (None, "None", "null") else int(_lpb)
    m1_graph = GPT2_M1Graph(
        depth=cfg.model.depth,
        num_layers=_nl,
        vocab_size=len(tokenizer),
        layers_per_block=_lpb,
        n_hidden=cfg.model.n_hidden,
        n_heads=cfg.model.n_heads,
        max_seq_len=cfg.data.block_size,
        dropout=cfg.model.dropout,
        use_noise=cfg.model.use_noise,
        noise_std=cfg.model.noise_std,
        noise_schedule=cfg.model.noise_schedule,
        use_variance_loss_scaling=cfg.model.use_variance_loss_scaling,
        kl_loss_scale=cfg.model.kl_loss_scale,
        use_mlp=cfg.model.use_mlp,
        weight_tying=cfg.model.weight_tying,
        share_lm_head=cfg.model.share_lm_head,
        delta=cfg.model.delta,
        use_right_norm=cfg.model.use_right_norm,
        scale_u_right=cfg.model.scale_u_right,
        train_depth0_ce_only=cfg.training.train_depth0_ce_only,
        train_depth0_kl_only=cfg.training.train_depth0_kl_only,
        discard_all_kl_loss=cfg.training.discard_all_kl_loss,
    )
    m1_graph.parallel = bool(cfg.model.get("parallel", False))
    model = ModelWrapper(m1_graph).to(device)
    if cfg.training.get("compile_blocks", False):
        # Fuse each GPT2Block via inductor; the tree/inversion logic stays eager (autograd.grad
        # through compiled blocks is handled by AOTAutograd). Verified equivalent before use.
        _n_c = 0
        for _m in model.modules():
            if isinstance(_m, GPT2Block):
                _m.compile(); _n_c += 1
        print(f"[compile_blocks] compiled {_n_c} GPT2Block modules")
    if cfg.training.pretrained_path is not None:
        # map to CPU and free: a GPU-mapped state dict stays resident (~params bytes/rank)
        ckpt = torch.load(cfg.training.pretrained_path, map_location="cpu")
        model.load_state_dict(ckpt)
        del ckpt
        torch.cuda.empty_cache()
        print(f"Loaded pretrained checkpoint from {cfg.training.pretrained_path}")
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n===== Model Parameters =====")
    print(f"Total parameters: {num_params:,}")
    print(f"Trainable parameters: {num_trainable:,}\n")
    if use_wandb:
        wandb.log({"Total Parameters": num_params, "Trainable Parameters": num_trainable})
    # startswith: under DDP device is "cuda:<rank>", and `== "cuda"` silently disabled
    # bf16 autocast on every DDP rank (fp32 SIMT gemms, ~3x slower + ~2x memory).
    if cfg.training.mixed_precision not in (None, "bf16"):
        raise ValueError("TreeProp supports full precision or bf16 training")
    use_amp = (cfg.training.mixed_precision == "bf16") and str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if use_amp else None
    epochs = cfg.training.epochs
    batch_size = cfg.training.batch_size
    lr = cfg.training.lr
    if ddp:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_data, shuffle=True)
        train_loader = DataLoader(train_data, batch_size=batch_size, sampler=train_sampler, collate_fn=collate_batch)
    else:
        train_sampler = None
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, collate_fn=collate_batch)
    test_loader = DataLoader(test_data, batch_size=batch_size, collate_fn=collate_batch)
    grad_accum = int(cfg.training.gradient_accumulation_steps)
    if grad_accum < 1 or len(train_loader) == 0:
        raise ValueError("Training requires a nonempty loader and positive gradient accumulation")
    interior_mult = cfg.training.get("interior_lr_mult", 1.0)
    if interior_mult != 1.0:
        out_nodes = {id(p) for n in m1_graph.nodes if n is not None and getattr(n, "has_output", False)
                     for p in list(n.left_model.parameters()) + list(n.ln_f.parameters())}
        interior, rest = [], []
        for p in model.parameters():
            (interior if (id(p) not in out_nodes and p.dim() >= 1 and not (p is model.tok_emb.weight or p is model.pos_emb.weight)) else rest).append(p)
        optimizer = AdamW([{"params": rest, "lr": lr},
                           {"params": interior, "lr": lr * interior_mult}],
                          lr=lr, weight_decay=cfg.training.weight_decay,
                          fused=bool(cfg.training.get("fused_adamw", False)) and str(device).startswith("cuda"))
        print(f"[lr groups] interior x{interior_mult}: {sum(p.numel() for p in interior):,} params")
    else:
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=cfg.training.weight_decay,
                          fused=bool(cfg.training.get("fused_adamw", False)) and str(device).startswith("cuda"))
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    warmup_steps = int(total_steps * cfg.training.warmup_ratio)
    if cfg.training.use_scheduler:
        if cfg.training.scheduler_type == "linear":
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        elif cfg.training.scheduler_type == "cosine":
            # scheduler = get_cosine_schedule_with_warmup(
            #     optimizer,
            #     num_warmup_steps=warmup_steps,
            #     num_training_steps=total_steps,
            #     num_cycles=cfg.training.scheduler_kwargs.num_cycles,
            #)
            raise NotImplementedError("Cosine scheduler not implemented yet.")
        elif cfg.training.scheduler_type == "constant_with_warmup":
            scheduler = get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            )
        elif cfg.training.scheduler_type == "one_sqrt":
            # 1-sqrt cooldown shape (Haegele et al. 2024): fast initial drop, gentle tail;
            # consistently beats linear in their ablations. Warmup then 1-sqrt(progress).
            def _one_sqrt(step):
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                den = max(1, total_steps - warmup_steps)
                return max(0.0, 1.0 - math.sqrt(min(1.0, (step - warmup_steps) / den)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _one_sqrt)
        else:
            raise ValueError(f"Unknown scheduler type: {cfg.training.scheduler_type}")
    else:
        scheduler = None

    best_metric = float("inf")
    start_epoch = 0
    auto_resume = cfg.training.get("auto_resume", False)
    if auto_resume:
        checkpoint_dir = cfg.training.checkpoint_dir          # stable across restarts (no timestamp)
    else:
        timestamp = os.environ.get("SLURM_JOB_ID") or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if ddp:
            stamp = [timestamp if ddp_rank == 0 else None]
            dist.broadcast_object_list(stamp, src=0)
            timestamp = stamp[0]
        checkpoint_dir = os.path.join(cfg.training.checkpoint_dir, timestamp)
    best_path = f"{checkpoint_dir}/best_model.pt"
    resume_path = f"{checkpoint_dir}/resume.pt"
    os.makedirs(checkpoint_dir, exist_ok=True)
    if auto_resume and os.path.exists(resume_path):
        # map to CPU: optimizer.load_state_dict casts states to param device; a GPU-mapped
        # rk would keep model+optimizer copies resident for the whole run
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
    if use_wandb:
        wandb.config.update({"checkpoint_dir": checkpoint_dir})
    model.train()
    model = model.to(device)
    # DDP: wrap ONLY the training forward; `model` stays unwrapped for eval/ckpt.
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        # static_graph: the used-parameter set is fixed across steps (settings null the SAME
        # losses every step), so DDP can cache the traversal find_unused does per step and
        # restore comm/compute overlap. Gradient math is unchanged -- speed only.
        if cfg.training.get("ddp_all_used", False):
            # every param is touched with a zero-contribution term each step (see train loop),
            # so the expensive per-step find_unused graph traversal can be skipped entirely
            # and gradient all-reduce overlaps backward again. Numerics unchanged (grads +0).
            ddp_model = DDP(model, device_ids=[int(os.environ.get("LOCAL_RANK", 0))],
                            find_unused_parameters=False, gradient_as_bucket_view=True)
        elif cfg.training.get("ddp_static_graph", False):
            ddp_model = DDP(model, device_ids=[int(os.environ.get("LOCAL_RANK", 0))],
                            find_unused_parameters=True, static_graph=True)
        else:
            ddp_model = DDP(model, device_ids=[int(os.environ.get("LOCAL_RANK", 0))],
                            find_unused_parameters=True)
        if cfg.training.get("ddp_bf16_compress", False):
            # halve all-reduce traffic (grads compressed to bf16 on the wire); rounding-level only
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as _dh
            ddp_model.register_comm_hook(dist.group.WORLD, _dh.bf16_compress_hook)
    else:
        ddp_model = model
    # ---- one-shot instrumentation: parameter counts + measured FLOPs/step (fwd+bwd).
    # Trajectory-neutral: RNG saved/restored; torch.autograd.grad (no DDP hooks fire).
    _tot_p = sum(p.numel() for p in model.parameters())
    _emb_p = sum(p.numel() for n, p in model.named_parameters()
                 if ("tok_emb" in n) or ("pos_emb" in n) or ("shared_lm_head" in n))
    print(f"[params] total={_tot_p} nonemb={_tot_p - _emb_p} "
          f"conv6ND_flops_per_token={6 * (_tot_p - _emb_p):.3e}", flush=True)
    _flops_step = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        _pb0 = next(iter(train_loader))
        _pi = _pb0["input_ids"].to(device)
        _pl = _pb0["labels"].to(device)
        _rng_cpu = torch.get_rng_state()
        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        with FlopCounterMode(display=False) as _fcm:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, _floss = model(_pi, _pl, log_wandb=False)
            torch.autograd.grad(_floss, [p for p in model.parameters() if p.requires_grad],
                                allow_unused=True)
        _flops_step = int(_fcm.get_total_flops())
        torch.set_rng_state(_rng_cpu)
        if _rng_cuda is not None:
            torch.cuda.set_rng_state_all(_rng_cuda)
        print(f"[flops] measured_per_step={_flops_step:.3e} (fwd+bwd, {_pi.numel()} "
              f"tokens/step/rank, per_token={_flops_step / max(1, _pi.numel()):.3e})", flush=True)
    except Exception as _fe:
        print(f"[flops] measurement unavailable: {type(_fe).__name__}: {_fe}", flush=True)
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
             "num_layers": int(getattr(m1_graph, "num_layers", 0)),
             "depth": int(m1_graph.depth),
             "flags": {"ce_only": bool(cfg.training.train_depth0_ce_only),
                       "kl_only": bool(cfg.training.train_depth0_kl_only),
                       "discard_kl": bool(cfg.training.discard_all_kl_loss)},
             "lr": float(cfg.training.lr), "epochs": int(epochs),
             "batch_size": int(cfg.training.batch_size), "block_size": int(cfg.data.block_size),
             "seed": int(cfg.get("seed", -1)), "dropout": float(cfg.model.dropout),
             "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
             "torch": torch.__version__, "start_epoch": int(start_epoch)})
    _run_t0 = time.time()
    _steps_done = 0
    _tok_cum = 0
    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        _ep_t0 = time.time()
        _tok_ep = 0
        _gn_sum, _gn_cnt = 0.0, 0
        _lean_sync = bool(cfg.training.get("lean_sync", False))
        _tl_t = torch.zeros((), device=device)
        _gn_sum_t = torch.zeros((), device=device)
        _gn_cnt_t = torch.zeros((), device=device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        log_batch_idx = torch.randint(0, len(train_loader), (1,)).item()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}",
                    # rank 0 only: N ranks flushing per-step bar updates through srun's IO
                    # forwarding into one shared log stalls each other (and barriers amplify it)
                    disable=bool(use_wandb) or (ddp and ddp_rank != 0),
                    mininterval=5.0)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            log_wandb = ((step == log_batch_idx)) and use_wandb
            # grad accumulation: all-reduce only on the micro-step that is followed by an
            # optimizer step (or the epoch's last micro-step, which feeds the tail step)
            _sync_now = ((step + 1) % grad_accum == 0) or (step + 1 == len(train_loader))
            _sync_ctx = (ddp_model.no_sync() if (ddp and grad_accum > 1 and not _sync_now)
                         else contextlib.nullcontext())
            with _sync_ctx:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    _, loss = ddp_model(input_ids, labels, log_wandb=log_wandb)
                    if ddp and cfg.training.get("ddp_all_used", False):
                        # zero-contribution touch of every param (grad += 0) so DDP can run with
                        # find_unused_parameters=False (skips its per-step graph traversal)
                        loss = loss + 0.0 * torch.stack(
                            [p.view(-1)[0] for p in model.parameters()]).sum()
                loss = loss / grad_accum
                if not _lean_sync:
                    _bad = not torch.isfinite(loss)
                    if ddp:
                        # collective decision: a per-rank skip would desynchronize DDP allreduce
                        _flag = torch.tensor([1.0 if _bad else 0.0], device=device)
                        dist.all_reduce(_flag)
                        _bad = _flag.item() > 0
                    if _bad:
                        optimizer.zero_grad(set_to_none=True)
                        _nf = getattr(m1_graph, "_nonfinite_skips", 0) + 1
                        m1_graph._nonfinite_skips = _nf
                        if _nf <= 20 or _nf % 100 == 0:
                            print(f"[nan-guard] skipped non-finite loss batch (total {_nf})", flush=True)
                        continue
                # lean_sync: skip the pre-backward loss barrier -- a non-finite loss yields
                # non-finite grads, so the (collective) grad guard below catches it one sync later.
                loss.backward()
            if _lean_sync:
                _tl_t += torch.nan_to_num(loss.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                total_loss += loss.item()
            _steps_done += 1
            _tok_ep += input_ids.numel()
            _tok_cum += input_ids.numel()
            if (step + 1) % grad_accum == 0:
                _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.clip_grad_norm)
                if _lean_sync:
                    # GPU-side accumulation + ONE fused cross-rank barrier per step
                    _fin = torch.isfinite(_gn)
                    _gn_sum_t += torch.nan_to_num(_gn, nan=0.0, posinf=0.0, neginf=0.0) * _fin
                    _gn_cnt_t += _fin
                    if ddp:
                        _gflag = (~_fin).float().reshape(1)
                        dist.all_reduce(_gflag)
                        _badg = _gflag.item() > 0
                    else:
                        _badg = bool((~_fin).item())
                else:
                    if torch.isfinite(_gn):
                        _gn_sum += float(_gn)
                        _gn_cnt += 1
                    _badg = not torch.isfinite(_gn)
                    if ddp:
                        _gflag = torch.tensor([1.0 if _badg else 0.0], device=device)
                        dist.all_reduce(_gflag)
                        _badg = _gflag.item() > 0
                if _badg:
                    optimizer.zero_grad(set_to_none=True)
                    m1_graph._nonfinite_skips = getattr(m1_graph, "_nonfinite_skips", 0) + 1
                    print(f"[nan-guard] skipped non-finite grad step", flush=True)
                    continue
                optimizer.step()
                if cfg.training.use_scheduler:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if not _lean_sync:
                pbar.set_postfix(loss=f"{total_loss / (step + 1):.4f}")
            elif step % 50 == 0:   # rare .item() so the bar stays informative without a per-step sync
                pbar.set_postfix(loss=f"{_tl_t.item() / (step + 1):.4f}")
        if _lean_sync:   # fold GPU-side accumulators back into the scalar bookkeeping
            total_loss = _tl_t.item()
            _gn_sum = _gn_sum_t.item()
            _gn_cnt = int(_gn_cnt_t.item())
        if (step + 1) % grad_accum != 0:
            # tail micro-batches: same finite-grad guard (collective under DDP) as the main step
            _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.clip_grad_norm)
            _badg = not torch.isfinite(_gn)
            if ddp:
                _gflag = torch.tensor([1.0 if _badg else 0.0], device=device)
                dist.all_reduce(_gflag)
                _badg = _gflag.item() > 0
            if _badg:
                m1_graph._nonfinite_skips = getattr(m1_graph, "_nonfinite_skips", 0) + 1
                print(f"[nan-guard] skipped non-finite grad tail step", flush=True)
            else:
                optimizer.step()
                if cfg.training.use_scheduler:
                    scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            avg_iter_loss = total_loss / (step + 1)
            pbar.set_postfix(loss=f"{avg_iter_loss:.4f}")
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train loss: {avg_loss:.4f}")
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
        val_paths = evaluate_lm_paths(model, valid_loader, device, vocab_size=len(tokenizer))
        # Select checkpoints using deployed-chain validation loss.
        val_loss = val_paths["sequential"]["loss"]
        val_ppl = val_paths["sequential"]["ppl"]
        _erec = {"type": "epoch", "epoch": int(epoch + 1), "train_loss": float(avg_loss),
                 "val_loss": float(val_loss), "val_ppl": float(val_ppl),
                 "val_seq_loss": float(val_paths["sequential"]["loss"]),
                 "val_seq_ppl": float(val_paths["sequential"]["ppl"]),
                 "val_paths": {str(k): {"loss": float(m["loss"]), "ppl": float(m["ppl"])}
                               for k, m in val_paths.items()},
                 "lr": float(optimizer.param_groups[0]["lr"]),
                 "ep_secs": _ep_dt, "seg_secs": time.time() - _run_t0,
                 "tokens": int(_tok_ep), "tokens_cum": int(_tok_cum),
                 "steps_cum": int(_steps_done), "world": _world,
                 "tok_per_sec": _tok_ep * _world / _ep_dt,
                 "grad_norm_mean": _gn_sum / max(1, _gn_cnt),
                 "peak_alloc_gb": _peak_alloc, "peak_reserved_gb": _peak_res,
                 "ep_flops": (_flops_step * (_tok_ep / max(1, _pi.numel())) * _world
                              if _flops_step else None)}
        _tk = max((k for k in val_paths if isinstance(k, tuple)), key=len, default=None)
        if _tk is not None:
            _erec["val_tree_loss"] = float(val_paths[_tk]["loss"])
            _erec["val_tree_ppl"] = float(val_paths[_tk]["ppl"])
        _mwrite(_erec)

        print("\n---- Per-path validation ----")
        for path, m in val_paths.items():
            print(f"Path {path} | loss={m['loss']:.4f} | ppl={m['ppl']:.2f}")
            if use_wandb:
                wandb.log({
                    f"path/{path}/val_loss": m["loss"],
                    f"path/{path}/val_ppl": m["ppl"]
                })

        print(f"Validation loss: {val_loss:.4f} | Val ppl: {val_ppl:.2f}  (deployed chain)")
        # Per-epoch TEST eval is pure reporting (the final best-model eval below recomputes it).
        # test_eval_every: 1 = every epoch (original behavior); k = every k epochs; 0 = final epoch only.
        _tev = int(cfg.training.get("test_eval_every", 1))
        test_loss = test_ppl = float("nan")
        if (_tev > 0 and (epoch + 1) % _tev == 0) or (epoch + 1 == epochs):
            test_paths = evaluate_lm_paths(model, test_loader, device, vocab_size=len(tokenizer))
            test_loss = test_paths["sequential"]["loss"]
            test_ppl  = test_paths["sequential"]["ppl"]
            _ttk = max((k for k in test_paths if isinstance(k, tuple)), key=len, default=None)
            _mwrite({"type": "epoch_test", "epoch": int(epoch + 1),
                     "test_loss": float(test_loss), "test_ppl": float(test_ppl),
                     "test_seq_loss": float(test_paths["sequential"]["loss"]),
                     "test_seq_ppl": float(test_paths["sequential"]["ppl"]),
                     "test_tree_loss": (float(test_paths[_ttk]["loss"]) if _ttk else None),
                     "test_tree_ppl": (float(test_paths[_ttk]["ppl"]) if _ttk else None),
                     "test_paths": {str(k): {"loss": float(m["loss"]), "ppl": float(m["ppl"])}
                                    for k, m in test_paths.items()}})
            print(f"Test loss (deployed chain): {test_loss:.4f} | Test ppl: {test_ppl:.2f}\n")
            print("---- Per-path TEST results ----")
            for path, m in test_paths.items():
                print(f"Path {path} | loss={m['loss']:.4f} | ppl={m['ppl']:.2f}")
                if use_wandb:
                    wandb.log({
                        f"path/{path}/test_loss": m["loss"],
                        f"path/{path}/test_ppl": m["ppl"]
                    })
        if cfg.training.save_best and val_loss < best_metric:
            best_metric = val_loss
            if ddp_rank == 0:
                torch.save(model.state_dict(), best_path)
            print(f"Saved new best model to {best_path}")
        if auto_resume:   # full resume state (model+opt+sched+epoch) so a walltime kill can restart correctly
            if ddp_rank == 0:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict() if scheduler is not None else None,
                            "epoch": epoch, "best_metric": best_metric}, resume_path)
            print(f"[auto_resume] saved resume checkpoint at epoch {epoch+1}")
        if use_wandb:
            wandb.log({
                "Learning Rate": optimizer.param_groups[0]['lr'],
                "Train Loss": avg_loss,
                "Validation Loss": val_loss,
                "Validation PPL": torch.exp(torch.tensor(val_loss)).item(),
                "Sequential Loss": val_paths["sequential"]["loss"],
                "Sequential PPL": val_paths["sequential"]["ppl"],
                "Test Loss": test_loss,
                "Test PPL": test_ppl,
                "Epoch": epoch + 1
            })
        model.train()
    if ddp:
        dist.barrier()
    if cfg.training.load_best_model and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        print("Loaded best model checkpoint for final eval.")
    if cfg.training.load_best_model:
        _fvp = evaluate_lm_paths(model, valid_loader, device, vocab_size=len(tokenizer))
        _ftp = evaluate_lm_paths(model, test_loader, device, vocab_size=len(tokenizer))
        _fvt = max((k for k in _fvp if isinstance(k, tuple)), key=len, default=None)
        _ftt = max((k for k in _ftp if isinstance(k, tuple)), key=len, default=None)
        val_loss, val_ppl = ((_fvp[_fvt]["loss"], _fvp[_fvt]["ppl"]) if _fvt else
                             (_fvp["sequential"]["loss"], _fvp["sequential"]["ppl"]))
        test_loss, test_ppl = ((_ftp[_ftt]["loss"], _ftp[_ftt]["ppl"]) if _ftt else
                               (_ftp["sequential"]["loss"], _ftp["sequential"]["ppl"]))
        print("\n=== Final (Best Model) ===")
        print(f"Best Validation loss: {val_loss:.4f} | ppl: {val_ppl:.2f}  (deepest tree path)")
        print(f"Best Test loss: {test_loss:.4f} | ppl: {test_ppl:.2f}  (deepest tree path)")
        print(f"Best SEQ (deployed chain): val {_fvp['sequential']['loss']:.4f} | "
              f"ppl {_fvp['sequential']['ppl']:.2f} ; test {_ftp['sequential']['loss']:.4f} | "
              f"ppl {_ftp['sequential']['ppl']:.2f}")
        _mwrite({"type": "final",
                 "best_val_loss": float(val_loss), "best_val_ppl": float(val_ppl),
                 "best_test_loss": float(test_loss), "best_test_ppl": float(test_ppl),
                 "best_val_seq_loss": float(_fvp["sequential"]["loss"]),
                 "best_val_seq_ppl": float(_fvp["sequential"]["ppl"]),
                 "best_test_seq_loss": float(_ftp["sequential"]["loss"]),
                 "best_test_seq_ppl": float(_ftp["sequential"]["ppl"])})
    if use_wandb:
        wandb.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    train()