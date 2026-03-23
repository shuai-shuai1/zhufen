from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.utils.data as Data
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import Tensor, nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from mix_data_pos_all import (
    WINDOW_SIZE,
    mix_data_gen,
    mix_data_gen_domain_adaptive,
    read_dfs,
    target_domain_data_gen,
)
from ModernTCN import ModernTCNnew, ModernTCNwithCluster
from my_datastes import MyDataSet, MyDataSetWithCluster
from my_tools import seed_everything
from precluster import PreclusterModule
from domain_adaptive import ProgressiveTraining


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2nd EBDSC - 3060 profile with domain adaptation + offline precluster integration"
    )
    parser.add_argument("--mode", choices=["baseline", "domain_adapt", "two_stage"], default="baseline")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--run_name", type=str, default="")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum_steps", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", action="store_true", default=True)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--max_epoch", type=int, default=400)
    parser.add_argument("--re_gen_data_epoch", type=int, default=1)
    parser.add_argument("--hard", type=float, default=0.8)
    parser.add_argument(
        "--fallback_profiles",
        type=str,
        default="16x3,12x4,8x6",
        help="OOM fallback profiles in format 'batchxaccum,batchxaccum,...'",
    )
    parser.add_argument("--auto_profile_fallback", action="store_true", default=False)

    parser.add_argument("--train_size1", type=int, default=100)
    parser.add_argument("--train_size2", type=int, default=100)
    parser.add_argument("--valid_size1", type=int, default=20)
    parser.add_argument("--valid_size2", type=int, default=50)
    parser.add_argument("--test_size1", type=int, default=20)
    parser.add_argument("--test_size2", type=int, default=50)
    parser.add_argument(
        "--difficulty",
        type=str,
        default="mixed",
        choices=["easy", "medium", "hard", "mixed", "progressive"],
    )

    parser.add_argument("--model", type=str, default="modernTCN")
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--ls", type=int, default=51)
    parser.add_argument("--ss", type=int, default=5)
    parser.add_argument("--dp", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--scheduler_step_size", type=int, default=50)
    parser.add_argument("--scheduler_gamma", type=float, default=0.5)

    parser.add_argument("--use_precluster_cache", action="store_true", default=True)
    parser.add_argument("--precluster_cache_dir", type=str, default="precluster_cache")
    parser.add_argument("--precluster_fit_max_points", type=int, default=200000)
    parser.add_argument("--precluster_noise_hint", type=float, default=0.2)
    parser.add_argument("--precluster_target_clusters", type=int, default=12)

    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--log_dir", type=str, default="saved_models/runs")
    parser.add_argument("--save_latest_every", type=int, default=1, help="save latest checkpoint every N epochs")
    parser.add_argument("--resume_latest", action="store_true", default=False, help="resume from <run_name>_latest.pth")
    parser.add_argument("--resume_checkpoint", type=str, default="", help="resume from an explicit checkpoint path")
    parser.add_argument(
        "--keep_epoch_checkpoints",
        action="store_true",
        default=False,
        help="save per-epoch checkpoints in addition to latest/best",
    )
    return parser.parse_args()


def parse_profiles(text: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        b, a = token.lower().split("x")
        pairs.append((int(b), int(a)))
    if len(pairs) == 0:
        return [(16, 3), (12, 4), (8, 6)]
    return pairs


def _save_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_checkpoint(path: Path, map_location: torch.device) -> dict:
    """Load full training state across PyTorch versions.

    PyTorch 2.6+ defaults to weights_only=True, which cannot restore our
    optimizer/scheduler/history payload. We explicitly request full load, and
    keep a fallback for older versions that do not support this kwarg.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict):
    if not state:
        return

    def _to_rng_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", dtype=torch.uint8).clone()
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value.astype(np.uint8, copy=False)).to(device="cpu")
        if isinstance(value, (list, tuple)):
            return torch.tensor(list(value), dtype=torch.uint8)
        return None

    if "python" in state:
        try:
            random.setstate(state["python"])
        except Exception as exc:
            print(f"[WARN] Skip restoring python RNG state: {exc}")

    if "numpy" in state:
        try:
            np.random.set_state(state["numpy"])
        except Exception as exc:
            print(f"[WARN] Skip restoring numpy RNG state: {exc}")

    if "torch" in state:
        try:
            torch_state = _to_rng_tensor(state["torch"])
            if torch_state is not None:
                torch.random.set_rng_state(torch_state)
            else:
                print("[WARN] Skip restoring torch RNG state: unsupported state type.")
        except Exception as exc:
            print(f"[WARN] Skip restoring torch RNG state: {exc}")

    if torch.cuda.is_available() and "cuda" in state:
        try:
            raw_cuda_state = state["cuda"]
            if isinstance(raw_cuda_state, (list, tuple)):
                cuda_states = []
                for item in raw_cuda_state:
                    tensor = _to_rng_tensor(item)
                    if tensor is not None:
                        cuda_states.append(tensor)
                if cuda_states:
                    torch.cuda.set_rng_state_all(cuda_states)
            else:
                tensor = _to_rng_tensor(raw_cuda_state)
                if tensor is not None:
                    torch.cuda.set_rng_state(tensor)
        except Exception as exc:
            print(f"[WARN] Skip restoring cuda RNG state: {exc}")


def _save_training_checkpoint(
    path: Path,
    *,
    run_id: str,
    mode: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: GradScaler,
    best_macro_f1: float,
    best_epoch: int,
    history: dict,
    args: argparse.Namespace,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "run_id": run_id,
        "mode": mode,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_valid_macro_f1": float(best_macro_f1),
        "best_epoch": int(best_epoch),
        "history": history,
        "args": vars(args),
        "rng_state": _capture_rng_state(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _resolve_resume_checkpoint(
    args: argparse.Namespace,
    save_dir: Path,
    run_id: str,
) -> Path | None:
    if args.resume_checkpoint.strip():
        ckpt = Path(args.resume_checkpoint.strip())
        return ckpt if ckpt.exists() else None
    if args.resume_latest:
        latest = save_dir / f"{run_id}_latest.pth"
        return latest if latest.exists() else None
    return None


def make_data(d: List[List[np.ndarray]]) -> tuple[Tensor, Tensor]:
    inputs = np.array([i[0] for i in d], dtype=np.float32)
    targets = np.array([i[-1] for i in d], dtype=np.int64) - 1
    return torch.FloatTensor(inputs), torch.LongTensor(targets)


def criterion(outputs: torch.Tensor, targets: torch.Tensor):
    return nn.CrossEntropyLoss()(outputs.view(-1, 12), targets.view(-1))


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_weighted": float(precision_score(targets, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(targets, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }


def evaluate(model: nn.Module, loader: Data.DataLoader, device: torch.device, use_cluster_feature: bool) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    predictions = []
    targets_all = []
    with torch.no_grad():
        for batch in loader:
            if use_cluster_feature:
                inputs, targets, cluster_feature = batch
                inputs = inputs.to(device)
                targets = targets.to(device)
                cluster_feature = cluster_feature.to(device)
                outputs = model(inputs, cluster_feature)
            else:
                inputs, targets = batch
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += float(loss.item())
            predictions.append(torch.argmax(outputs.view(-1, 12), dim=-1).cpu().numpy())
            targets_all.append(targets.view(-1).cpu().numpy())

    pred = np.concatenate(predictions, axis=0)
    tgt = np.concatenate(targets_all, axis=0)
    metric = compute_metrics(pred, tgt)
    metric["loss"] = total_loss / max(1, len(loader))
    return metric


def train_one_epoch(
    model: nn.Module,
    loader: Data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    use_cluster_feature: bool,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    for step, batch in enumerate(loader):
        if use_cluster_feature:
            inputs, labels, cluster_feature = batch
            inputs = inputs.to(device)
            labels = labels.to(device)
            cluster_feature = cluster_feature.to(device)
        else:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)
            cluster_feature = None

        with autocast(enabled=use_amp):
            outputs = model(inputs, cluster_feature) if use_cluster_feature else model(inputs)
            loss = criterion(outputs, labels)
            loss_for_backward = loss / max(1, grad_accum_steps)

        scaler.scale(loss_for_backward).backward()
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        running_loss += float(loss.item())
    return running_loss / max(1, len(loader))


def _build_cache_path(cache_dir: Path, run_id: str, epoch: int, split: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{run_id}_ep{epoch:04d}_{split}.npz"


def _window_precluster(precluster: PreclusterModule, inputs_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, seq_len, _ = inputs_np.shape
    labels = np.zeros((n, seq_len), dtype=np.int64)
    confidence = np.zeros((n, seq_len), dtype=np.float32)
    for i in range(n):
        l, c = precluster.transform(inputs_np[i])
        labels[i] = l
        confidence[i] = c
    return labels, confidence


def _fit_precluster(precluster: PreclusterModule, train_inputs_np: np.ndarray, fit_max_points: int, hint_noise: float):
    flat = train_inputs_np.reshape(-1, train_inputs_np.shape[-1])
    if len(flat) > fit_max_points:
        idx = np.random.choice(len(flat), size=fit_max_points, replace=False)
        fit_x = flat[idx]
    else:
        fit_x = flat
    precluster.fit(fit_x, hint_noise_level=hint_noise)


def _load_or_build_cluster_cache(
    precluster: PreclusterModule,
    inputs_np: np.ndarray,
    cache_path: Path,
    use_cache: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if use_cache and cache_path.exists():
        data = np.load(cache_path)
        return data["labels"].astype(np.int64), data["confidence"].astype(np.float32)
    labels, confidence = _window_precluster(precluster, inputs_np)
    if use_cache:
        np.savez_compressed(cache_path, labels=labels, confidence=confidence)
    return labels, confidence


def build_epoch_loaders(
    mode: str,
    df_list: List,
    test_df_list: List,
    args: argparse.Namespace,
    epoch: int,
    run_id: str,
    difficulty: str,
) -> tuple[Data.DataLoader, Data.DataLoader, Data.DataLoader]:
    d_valid = mix_data_gen(df_list, args.valid_size1, args.valid_size2, n_jobs=20, if_time_reshap=True)
    d_testmini = target_domain_data_gen(test_df_list[2], args.test_size1, args.test_size2)

    if mode == "domain_adapt" or mode == "two_stage":
        d_train = mix_data_gen_domain_adaptive(
            df_list=df_list,
            size_1=args.train_size1,
            size_2=args.train_size2,
            n_jobs=25,
            difficulty=difficulty,
            use_domain_adaptive=True,
        )
    else:
        d_train = mix_data_gen(df_list, args.train_size1, args.train_size2, n_jobs=25, if_time_reshap=True)

    train_inputs, train_targets = make_data(d_train)
    valid_inputs, valid_targets = make_data(d_valid)
    test_inputs, test_targets = make_data(d_testmini)

    if mode != "two_stage":
        train_ds = MyDataSet(train_inputs, train_targets, hard=args.hard)
        valid_ds = MyDataSet(valid_inputs, valid_targets, hard=None)
        test_ds = MyDataSet(test_inputs, test_targets, hard=None)
    else:
        precluster = PreclusterModule(
            target_clusters=args.precluster_target_clusters,
            noise_strategy="knn_assign",
            confidence_threshold=0.5,
            random_state=args.seed + epoch,
        )
        _fit_precluster(
            precluster=precluster,
            train_inputs_np=train_inputs.numpy(),
            fit_max_points=args.precluster_fit_max_points,
            hint_noise=args.precluster_noise_hint,
        )

        cache_dir = Path(args.precluster_cache_dir)
        train_cache = _build_cache_path(cache_dir, run_id, epoch, "train")
        valid_cache = _build_cache_path(cache_dir, run_id, epoch, "valid")
        test_cache = _build_cache_path(cache_dir, run_id, epoch, "test")

        train_labels, train_conf = _load_or_build_cluster_cache(
            precluster=precluster,
            inputs_np=train_inputs.numpy(),
            cache_path=train_cache,
            use_cache=args.use_precluster_cache,
        )
        valid_labels, valid_conf = _load_or_build_cluster_cache(
            precluster=precluster,
            inputs_np=valid_inputs.numpy(),
            cache_path=valid_cache,
            use_cache=args.use_precluster_cache,
        )
        test_labels, test_conf = _load_or_build_cluster_cache(
            precluster=precluster,
            inputs_np=test_inputs.numpy(),
            cache_path=test_cache,
            use_cache=args.use_precluster_cache,
        )

        train_ds = MyDataSetWithCluster(
            train_inputs,
            train_targets,
            cluster_labels=train_labels,
            cluster_confidence=train_conf,
            hard=args.hard,
            target_clusters=args.precluster_target_clusters,
        )
        valid_ds = MyDataSetWithCluster(
            valid_inputs,
            valid_targets,
            cluster_labels=valid_labels,
            cluster_confidence=valid_conf,
            hard=None,
            target_clusters=args.precluster_target_clusters,
        )
        test_ds = MyDataSetWithCluster(
            test_inputs,
            test_targets,
            cluster_labels=test_labels,
            cluster_confidence=test_conf,
            hard=None,
            target_clusters=args.precluster_target_clusters,
        )

    train_loader = Data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    valid_loader = Data.DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    test_loader = Data.DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    return train_loader, valid_loader, test_loader


def _init_model(args: argparse.Namespace, mode: str, device: torch.device) -> nn.Module:
    common_kwargs = dict(
        D=128,
        ffn_ratio=args.ratio,
        num_layers=args.num_layers,
        large_sizes=args.ls,
        small_size=args.ss,
        backbone_dropout=0.0,
        head_dropout=args.dp,
        stem=False,
    )
    if mode == "two_stage":
        model = ModernTCNwithCluster(
            M=5,
            num_classes=12,
            cluster_feature_dim=args.precluster_target_clusters + 1,
            cluster_hidden_dim=64,
            **common_kwargs,
        )
    else:
        model = ModernTCNnew(5, 12, **common_kwargs)
    return model.to(device)


def run_training(args: argparse.Namespace) -> dict:
    if args.model != "modernTCN":
        raise ValueError("This training entry currently supports --model modernTCN only.")

    seed_everything(args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{args.cuda}" if use_cuda else "cpu")
    print(f"[INFO] CUDA Available: {use_cuda}, using {device}")
    print(
        f"[INFO] 3060 profile -> batch={args.batch_size}, grad_accum={args.grad_accum_steps}, "
        f"num_workers={args.num_workers}, pin_memory={args.pin_memory}, amp={args.amp}"
    )

    now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_name.strip() if args.run_name else f"{args.mode}_{now}"
    log_dir = Path(args.log_dir)
    save_dir = Path(args.save_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = log_dir / f"{run_id}.json"
    best_ckpt_path = save_dir / f"{run_id}_best.pth"
    latest_ckpt_path = save_dir / f"{run_id}_latest.pth"
    interrupt_ckpt_path = save_dir / f"{run_id}_interrupt.pth"

    df_list, test_df_list = read_dfs()
    progressive = ProgressiveTraining(total_epochs=args.max_epoch)
    model = _init_model(args, args.mode, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(args.scheduler_step_size)),
        gamma=float(args.scheduler_gamma),
    )
    scaler = GradScaler(enabled=args.amp and use_cuda)

    history = {
        "run_id": run_id,
        "mode": args.mode,
        "device": str(device),
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "num_workers": args.num_workers,
        "pin_memory": bool(args.pin_memory),
        "amp": bool(args.amp and use_cuda),
        "epochs": [],
    }

    best_macro_f1 = -1.0
    best_epoch = -1
    start_epoch = 0
    resumed_from = ""
    use_cluster_feature = args.mode == "two_stage"
    train_loader = valid_loader = test_loader = None

    resume_ckpt = _resolve_resume_checkpoint(args=args, save_dir=save_dir, run_id=run_id)
    if resume_ckpt is not None:
        state = _load_checkpoint(resume_ckpt, map_location=device)
        ckpt_run_id = state.get("run_id", run_id)
        if ckpt_run_id != run_id:
            run_id = ckpt_run_id
            run_log_path = log_dir / f"{run_id}.json"
            best_ckpt_path = save_dir / f"{run_id}_best.pth"
            latest_ckpt_path = save_dir / f"{run_id}_latest.pth"
            interrupt_ckpt_path = save_dir / f"{run_id}_interrupt.pth"
            history["run_id"] = run_id
        print(f"[INFO] Resuming from checkpoint: {resume_ckpt}")
        resumed_from = str(resume_ckpt)
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        best_macro_f1 = float(state.get("best_valid_macro_f1", best_macro_f1))
        best_epoch = int(state.get("best_epoch", best_epoch))
        if "history" in state and isinstance(state["history"], dict):
            history = state["history"]
            history["run_id"] = run_id
            history["mode"] = args.mode
            history["device"] = str(device)
        start_epoch = int(state.get("epoch", -1)) + 1
        _restore_rng_state(state.get("rng_state", {}))
        print(f"[INFO] Resume start epoch: {start_epoch}")

    if start_epoch >= args.max_epoch:
        summary = {
            "run_id": run_id,
            "mode": args.mode,
            "resumed_from": resumed_from,
            "best_epoch": best_epoch,
            "best_valid_macro_f1": best_macro_f1,
            "best_checkpoint": str(best_ckpt_path),
            "latest_checkpoint": str(latest_ckpt_path),
            "history_path": str(run_log_path),
            "status": "already_finished",
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    try:
        epoch_bar = tqdm(range(start_epoch, args.max_epoch), desc="training")
        for epoch in epoch_bar:
            if args.difficulty == "progressive":
                difficulty = progressive.sample_difficulty(epoch)
            else:
                difficulty = args.difficulty

            if (epoch % max(1, args.re_gen_data_epoch) == 0) or train_loader is None:
                train_loader, valid_loader, test_loader = build_epoch_loaders(
                    mode=args.mode,
                    df_list=df_list,
                    test_df_list=test_df_list,
                    args=args,
                    epoch=epoch,
                    run_id=run_id,
                    difficulty=difficulty,
                )

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=args.amp and use_cuda,
                grad_accum_steps=max(1, args.grad_accum_steps),
                use_cluster_feature=use_cluster_feature,
            )
            scheduler.step()

            valid_metrics = evaluate(model, valid_loader, device, use_cluster_feature=use_cluster_feature)
            test_metrics = evaluate(model, test_loader, device, use_cluster_feature=use_cluster_feature)

            row = {
                "epoch": epoch,
                "difficulty": difficulty,
                "train_loss": train_loss,
                "valid": valid_metrics,
                "test_scene3_mini": test_metrics,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.setdefault("epochs", [])
            history["epochs"].append(row)

            macro_f1 = valid_metrics["f1_macro"]
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_epoch = epoch
                _save_training_checkpoint(
                    best_ckpt_path,
                    run_id=run_id,
                    mode=args.mode,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_macro_f1=best_macro_f1,
                    best_epoch=best_epoch,
                    history=history,
                    args=args,
                )

            if (epoch - start_epoch) % max(1, args.save_latest_every) == 0:
                _save_training_checkpoint(
                    latest_ckpt_path,
                    run_id=run_id,
                    mode=args.mode,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_macro_f1=best_macro_f1,
                    best_epoch=best_epoch,
                    history=history,
                    args=args,
                )

            if args.keep_epoch_checkpoints:
                per_epoch_path = save_dir / f"{run_id}_ep{epoch:04d}.pth"
                _save_training_checkpoint(
                    per_epoch_path,
                    run_id=run_id,
                    mode=args.mode,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_macro_f1=best_macro_f1,
                    best_epoch=best_epoch,
                    history=history,
                    args=args,
                )

            epoch_bar.set_description(
                f"ep={epoch} train={train_loss:.4f} val_f1m={valid_metrics['f1_macro']:.4f} "
                f"test_f1m={test_metrics['f1_macro']:.4f}"
            )
            _save_json_atomic(run_log_path, history)

    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted by user. Saving interrupt checkpoint...")
        last_epoch = history["epochs"][-1]["epoch"] if history.get("epochs") else start_epoch - 1
        _save_training_checkpoint(
            interrupt_ckpt_path,
            run_id=run_id,
            mode=args.mode,
            epoch=last_epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_macro_f1=best_macro_f1,
            best_epoch=best_epoch,
            history=history,
            args=args,
        )
        _save_json_atomic(run_log_path, history)
        summary = {
            "run_id": run_id,
            "mode": args.mode,
            "resumed_from": resumed_from,
            "best_epoch": best_epoch,
            "best_valid_macro_f1": best_macro_f1,
            "best_checkpoint": str(best_ckpt_path),
            "latest_checkpoint": str(latest_ckpt_path),
            "interrupt_checkpoint": str(interrupt_ckpt_path),
            "history_path": str(run_log_path),
            "status": "interrupted",
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    # final latest snapshot
    if history.get("epochs"):
        last_epoch = history["epochs"][-1]["epoch"]
        _save_training_checkpoint(
            latest_ckpt_path,
            run_id=run_id,
            mode=args.mode,
            epoch=last_epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_macro_f1=best_macro_f1,
            best_epoch=best_epoch,
            history=history,
            args=args,
        )
    _save_json_atomic(run_log_path, history)

    summary = {
        "run_id": run_id,
        "mode": args.mode,
        "resumed_from": resumed_from,
        "best_epoch": best_epoch,
        "best_valid_macro_f1": best_macro_f1,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "history_path": str(run_log_path),
        "status": "completed",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    args = parse_args()
    profiles = parse_profiles(args.fallback_profiles)

    if not args.auto_profile_fallback:
        run_training(args)
        return

    last_error = None
    for batch, accum in profiles:
        print(f"[INFO] Try profile batch={batch}, grad_accum={accum}")
        args.batch_size = batch
        args.grad_accum_steps = accum
        try:
            run_training(args)
            return
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg:
                print(f"[WARN] OOM with profile {batch}x{accum}, fallback to next profile.")
                torch.cuda.empty_cache()
                last_error = exc
                continue
            raise
    if last_error is not None:
        raise last_error


if __name__ == "__main__":
    main()
