"""Shared baseline trainer with full-scan validation and atomic checkpoints."""

import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.optim.lr_scheduler import LRScheduler

from src.utils.config import now_gmt7
from .inference import predict_logits
from src.models.improvements import canonical_run


class LinearWarmupCosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, warmup_epochs=5, max_epochs=120, min_lr=0.0, last_epoch=-1):
        if max_epochs < 1 or not 0 <= warmup_epochs < max_epochs:
            raise ValueError("Require max_epochs >= 1 and 0 <= warmup_epochs < max_epochs")
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            return [base * (epoch + 1) / self.warmup_epochs for base in self.base_lrs]
        progress = min(1.0, (epoch - self.warmup_epochs) /
                       max(1, self.max_epochs - self.warmup_epochs - 1))
        return [self.min_lr + (base - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
                for base in self.base_lrs]


def forward_patches(model, image, batch):
    if getattr(model, "context", None) is not None:
        cases = [model.context.encode(small.to(image.device).unsqueeze(0), geometry)
                 for small, geometry in zip(batch["global_images"], batch["global_geometry"])]
        return model(image, context_features=cases, patch_geometry=batch["patch_to_full"],
                     case_index=batch["case_index"])
    if getattr(model, "conditioner", None) is not None:
        return model(image, metadata=batch["metadata"].to(image.device))
    return model(image)


class Trainer:
    def __init__(self, model, optimizer, criterion, scheduler=None, device=None,
                 use_amp=True, grad_clip=1.0, val_roi_size=(96, 96, 96),
                 sw_batch_size=1, sw_overlap=0.5, prob_threshold=0.5,
                 val_interval=1, early_stopping_patience=0,
                 early_stopping_min_epochs=0, save_last_every=1,
                 grad_accum_steps=1):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.optimizer, self.criterion, self.scheduler = optimizer, criterion, scheduler
        model_parameters = {id(parameter) for parameter in self.model.parameters()}
        optimizer_parameters = {id(parameter) for group in optimizer.param_groups
                                for parameter in group["params"]}
        if model_parameters != optimizer_parameters:
            raise ValueError("Move the model to the training device before constructing its optimizer")
        self.amp_enabled = bool(use_amp and self.device.type == "cuda" and
                                torch.cuda.is_bf16_supported())
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.grad_clip = grad_clip
        self.val_roi_size = tuple(val_roi_size)
        self.sw_batch_size, self.sw_overlap = sw_batch_size, sw_overlap
        if not 0 < prob_threshold < 1:
            raise ValueError("prob_threshold must be between zero and one")
        self.prob_threshold = prob_threshold
        self.val_interval = max(1, int(val_interval))
        self.early_stopping_patience = max(0, int(early_stopping_patience))
        self.early_stopping_min_epochs = max(0, int(early_stopping_min_epochs))
        self.save_last_every = max(1, int(save_last_every))
        self.grad_accum_steps = max(1, int(grad_accum_steps))

    def _epoch(self, loader, training):
        self.model.train(training)
        acc_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        loss_sum = torch.zeros((), dtype=torch.float64, device=acc_device)
        dice_sum = torch.zeros((), dtype=torch.float64, device=acc_device)
        count = 0
        seg_sum = boundary_sum = 0.0
        context_encodes = 0
        num_batches = len(loader) if hasattr(loader, "__len__") else None
        accum = self.grad_accum_steps if training else 1
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        step = 0
        for step, batch in enumerate(loader, 1):
            if training:
                context_encodes += len(batch.get("global_images", ()))
                image = batch["image"].to(self.device, dtype=torch.float32, non_blocking=True)
                target = batch["mask"].to(self.device, dtype=torch.float32, non_blocking=True)
            else:
                image = batch["image"]
                target = batch["mask"]
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                    enabled=self.amp_enabled):
                    if training:
                        outputs = forward_patches(self.model, image, batch)
                    else:
                        outputs = predict_logits(
                            self.model, image, self.device,
                            self.val_roi_size, self.sw_batch_size,
                            self.sw_overlap,
                            stitch_on_device=(self.device.type == "cuda"), metadata=batch.get("metadata"),
                        )
                        target = target.to(outputs.device, dtype=torch.float32, non_blocking=True)
                    if isinstance(outputs, dict):
                        if "boundary" not in batch:
                            raise ValueError("Boundary training requires a boundary-enabled training loader")
                        boundary = batch["boundary"].to(target.device, dtype=torch.float32, non_blocking=True)
                        seg_term, boundary_term = self.criterion.components(outputs, target, boundary)
                        loss = seg_term + self.criterion.boundary_weight * boundary_term
                        seg_sum += seg_term.detach().item() * len(image)
                        boundary_sum += boundary_term.detach().item() * len(image)
                    else:
                        loss = self.criterion(outputs, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                if training:
                    if accum == 1:
                        window_len = 1
                    elif num_batches is not None:
                        chunk_start = ((step - 1) // accum) * accum
                        window_len = min(accum, num_batches - chunk_start)
                    else:
                        window_len = accum
                    (loss if window_len == 1 else loss / window_len).backward()
                    if (step % accum == 0) or (num_batches is not None and step == num_batches):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip,
                                                       error_if_nonfinite=True)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
            logits = outputs["seg"] if isinstance(outputs, dict) else outputs
            pred = logits.detach().float().sigmoid() >= self.prob_threshold
            truth = target.bool()
            dims = (1, 2, 3, 4)
            denominator = pred.sum(dims) + truth.sum(dims)
            dice = torch.where(denominator > 0,
                               2 * (pred & truth).sum(dims) / denominator.clamp_min(1), 1.0)
            batch_n = image.shape[0]
            count += batch_n
            loss_sum = loss_sum + loss.detach().to(acc_device, dtype=torch.float64) * batch_n
            dice_sum = dice_sum + dice.sum().to(acc_device, dtype=torch.float64)
        if training and num_batches is None and count > 0 and (step % accum != 0):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip,
                                           error_if_nonfinite=True)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if not count:
            raise ValueError("Empty loader")
        result = {"loss": float((loss_sum / count).item()), "dice": float((dice_sum / count).item())}
        if training:
            result["context_encodes"] = context_encodes
            if hasattr(self.criterion, "boundary_weight"):
                result.update(seg_loss=seg_sum / count, boundary_loss=boundary_sum / count,
                              total_loss=result["loss"], boundary_weight=self.criterion.boundary_weight)
        return result

    @staticmethod
    def _atomic_torch_save(data, path):
        temporary = path.with_suffix(".tmp")
        try:
            torch.save(data, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def fit(self, train_loader, val_loader, epochs, output_dir, run_config=None,
            resume=True, provenance=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        last_path, best_path = output_dir / "last.pt", output_dir / "best.pt"
        history_path = output_dir / "history.csv"
        summary_path = output_dir / "run_summary.json"
        history, best_dice, best_epoch, start_epoch = [], -1.0, 0, 0
        stopped_early = False
        run_config = run_config or {}
        if not resume and any(p.exists() for p in (last_path, best_path, history_path)):
            raise FileExistsError(f"Existing run at {output_dir}; choose a fresh output directory")
        if resume and summary_path.exists():
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing_summary.get("completed") and existing_summary.get("stopped_early"):
                if canonical_run(existing_summary.get("run_config", {})) != canonical_run(run_config):
                    raise ValueError("Checkpoint configuration differs; use a fresh output directory")
                print(
                    f"[{now_gmt7()}] [SKIP] {output_dir.name} already completed "
                    f"(stopped_early at ep {existing_summary.get('last_epoch')}, "
                    f"best_val_dice={existing_summary.get('best_val_dice', 0):.4f})",
                    flush=True,
                )
                if history_path.exists():
                    return pd.read_csv(history_path)
                return pd.DataFrame(history)
        if resume and (last_path.exists() or best_path.exists()):
            checkpoints = [torch.load(p, map_location="cpu", weights_only=True)
                           for p in (last_path, best_path) if p.exists()]
            checkpoint = max(checkpoints, key=lambda entry: entry["epoch"])
            if canonical_run(checkpoint["run_config"]) != canonical_run(run_config):
                raise ValueError("Checkpoint configuration differs; use a fresh output directory")
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if self.scheduler is not None and checkpoint.get("scheduler") is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = checkpoint["epoch"]
            best_dice, best_epoch = checkpoint["best_dice"], checkpoint["best_epoch"]
            if "history" in checkpoint:
                history = checkpoint["history"]
            elif history_path.exists():
                frame = pd.read_csv(history_path)
                history = frame.loc[frame.epoch <= start_epoch].to_dict("records")
            if start_epoch > epochs:
                raise ValueError("Checkpoint epoch exceeds configured training duration")
            if start_epoch == epochs:
                print(
                    f"[{now_gmt7()}] [SKIP] {output_dir.name} already finished "
                    f"{epochs}/{epochs} epochs (best_val_dice={best_dice:.4f}@ep{best_epoch})",
                    flush=True,
                )
            elif start_epoch > 0:
                print(
                    f"[{now_gmt7()}] [RESUME] {output_dir.name} from epoch {start_epoch}/{epochs} "
                    f"(best_val_dice={best_dice:.4f}@ep{best_epoch})",
                    flush=True,
                )
        last_epoch = start_epoch
        for epoch in range(start_epoch, epochs):
            start = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            train_start = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            train_start = time.perf_counter()
            train = self._epoch(train_loader, True)
            train_seconds = time.perf_counter() - train_start
            train_peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
            if self.scheduler is not None:
                self.scheduler.step()
            last_epoch = epoch + 1
            do_val = (last_epoch % self.val_interval == 0) or (last_epoch == epochs)
            improved = False
            if do_val:
                with torch.no_grad():
                    val = self._epoch(val_loader, False)
                improved = val["dice"] > best_dice
                if improved:
                    best_dice, best_epoch = val["dice"], last_epoch
                val_loss, val_dice = val["loss"], val["dice"]
                if (self.early_stopping_patience > 0 and
                        last_epoch < epochs and
                        last_epoch >= self.early_stopping_min_epochs and
                        best_epoch > 0 and
                        (last_epoch - best_epoch) >= self.early_stopping_patience):
                    stopped_early = True
            else:
                val_loss, val_dice = float("nan"), float("nan")
            history.append({
                "epoch": last_epoch, "lr": lr,
                "train_seconds": train_seconds, "train_seconds_per_step": train_seconds / len(train_loader),
                "train_peak_vram_bytes": train_peak, "context_encodes": train.get("context_encodes", 0),
                **{f"train_{key}": train[key] for key in ("seg_loss", "boundary_loss", "total_loss") if key in train},
                **({"boundary_weight": train["boundary_weight"]} if "boundary_weight" in train else {}),
                "train_loss": train["loss"], "train_dice": train["dice"],
                "val_loss": val_loss, "val_dice": val_dice,
            })
            save_last = do_val or (last_epoch % self.save_last_every == 0) or (last_epoch == epochs) or stopped_early
            if improved or save_last:
                checkpoint = {
                    "provenance": provenance or {},
                    "epoch": last_epoch, "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                    "val_dice": val_dice if do_val else best_dice,
                    "best_dice": best_dice,
                    "best_epoch": best_epoch, "run_config": run_config,
                }
                if improved:
                    self._atomic_torch_save(checkpoint, best_path)
                if save_last:
                    self._atomic_torch_save(checkpoint, last_path)
            pd.DataFrame(history).to_csv(history_path, index=False)
            elapsed = time.time() - start
            ts = now_gmt7()
            if do_val:
                print(f"[{ts}] Epoch {last_epoch}/{epochs} | {elapsed:.1f}s | "
                      f"train_loss={train['loss']:.4f} | val_dice={val_dice:.4f} (best={best_dice:.4f}@ep{best_epoch})",
                      flush=True)
            else:
                print(f"[{ts}] Epoch {last_epoch}/{epochs} | {elapsed:.1f}s | "
                      f"train_loss={train['loss']:.4f} | train_dice={train['dice']:.4f}",
                      flush=True)
            if stopped_early:
                print(f"[{ts}] [EARLY STOPPING] No val_dice improvement for {last_epoch - best_epoch} epochs "
                      f"(patience={self.early_stopping_patience}, min_epochs={self.early_stopping_min_epochs}). "
                      f"Stopping at epoch {last_epoch}/{epochs}.", flush=True)
                break
        summary = {"best_val_dice": best_dice, "best_epoch": best_epoch,
                   "last_epoch": last_epoch, "completed": True,
                   "stopped_early": stopped_early, "run_config": run_config}
        temporary = output_dir / "run_summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(summary_path)
        return pd.DataFrame(history)
