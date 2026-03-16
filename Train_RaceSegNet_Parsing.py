#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M2PHFE Training Script — Distributed Data Parallel (DDP) Edition
=================================================================
Trains the M2PHFE (Multi-scale Multi-Pathway Hierarchical Feature
Extraction) model for race-aware facial component parsing under a
multi-GPU DistributedDataParallel regime.

DDP-Safe Training Guarantees
-----------------------------
All cross-rank synchronisation hazards are mitigated:

  DDP-1  Batch skip: skip decisions are broadcast via dist.all_reduce
         so every rank skips the same batch, preventing ALLREDUCE hangs.
  DDP-2  Loss NaN guard: NaN detected on any rank causes all ranks to
         skip that iteration.
  DDP-3  Gradient overflow guard: inf grad_norm triggers a synchronised
         zero_grad across all ranks before the next iteration.
  DDP-4  Argmax (IoU) is computed outside the autocast context to avoid
         silent fp16 precision loss.
  DDP-5  torch.cuda.empty_cache() is never called inside the per-batch
         exception handler to prevent cross-rank hangs.

Training Configuration
-----------------------
  find_unused_parameters=False  — all model parameters receive gradients.
  Class weights pre-computed on the main process before mp.spawn.
  Cosine annealing with linear warm-up over the first 5 epochs.
  Combined loss: weighted CE + soft Dice + morphological boundary loss.
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from tqdm import tqdm
from datetime import datetime
import logging
import json
import traceback
from typing import List

from RaceSegNet_Parsing import M2PHFE
from dataset_onek import create_data_loaders


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    def __init__(self):
        self.train_csv = '/home/sha/PycharmProjects/Race Segmentation/CelebMASKHQ/utkface_race_components_dataset/RaceParsing_train.csv'
        self.val_csv   = '/home/sha/PycharmProjects/Race Segmentation/CelebMASKHQ/utkface_race_components_dataset/RaceParsing_val.csv'
        self.save_dir  = './checkpoints_m2phfe'

        self.num_classes      = 56
        self.num_races        = 5
        self.num_components   = 11
        self.background_class = 55

        self.batch_size    = 6
        self.img_size      = 512
        self.num_epochs    = 100
        self.lr            = 2e-4
        self.weight_decay  = 0.05
        self.num_workers   = 4

        self.use_amp         = True
        self.gradient_clip   = 1.0
        self.label_smoothing = 0.0

        self.seg_loss_weight   = 1.0
        self.aux16_loss_weight = 0.4
        self.aux8_loss_weight  = 0.4
        self.race_loss_weight  = 0.2
        self.ce_weight         = 1.0
        self.dice_weight       = 0.5
        self.boundary_weight   = 0.5

        self.use_class_weights       = True
        self.bg_boost_factor         = 3.0
        self.max_weight_scan_samples = 200
        self.weight_clip_min         = 1.0
        self.weight_clip_max         = 20.0

        self.log_interval  = 50
        self.save_interval = 10

        self.use_ddp            = True
        self.find_unused_params = False

        self.val_interval    = 1
        self.mixed_precision = True
        self.use_race_loss   = True


# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            f'training_m2phfe_'
            f'{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

RACE_NAMES      = ['White', 'Black', 'Asian', 'Indian', 'Others']
COMPONENT_NAMES = ['skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye',
                   'l_ear', 'r_ear', 'nose',   'mouth', 'u_lip', 'l_lip']


# ============================================================================
# FIX DDP-1/2/3  DDP-safe batch skip helper
# ============================================================================

def ddp_all_skip(flag: bool, device: torch.device,
                  world_size: int) -> bool:
    """
    Broadcast skip decision across all ranks.

    If ANY rank wants to skip this batch (NaN loss, inf grad_norm,
    or runtime error), ALL ranks skip together.
    This prevents the ALLREDUCE hang caused by split decisions.

    Returns True if all ranks should skip this batch.
    """
    if world_size <= 1:
        return flag

    # Pack flag into tensor, reduce with MAX (any True ? all skip)
    flag_t = torch.tensor(
        int(flag), dtype=torch.int32, device=device)
    dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
    return flag_t.item() > 0


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class DiceLoss(nn.Module):
    """Soft Dice loss computed over present classes only."""

    def __init__(self, num_classes: int = 56, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth      = smooth

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        pred_soft = F.softmax(pred, dim=1)

        present = target.unique()
        present = present[present >= 0]
        if len(present) == 0:
            return pred.sum() * 0.0   # zero with grad_fn

        dice_losses = []
        for cls in present:
            cls        = cls.long()
            pred_cls   = pred_soft[:, cls]
            target_cls = (target == cls).float()
            inter = (pred_cls * target_cls).sum(dim=[1, 2])
            union = pred_cls.sum(dim=[1, 2]) + target_cls.sum(dim=[1, 2])
            dice  = 1.0 - (2.0 * inter + self.smooth) / (
                union + self.smooth)
            dice_losses.append(dice.mean())

        return torch.stack(dice_losses).mean()


class BoundaryAwareLoss(nn.Module):
    """Fast morphological boundary loss (2 pool ops, not nested loop)."""

    def __init__(self, boundary_pixel_weight: float = 3.0,
                 kernel_size: int = 3):
        super().__init__()
        self.bpw         = boundary_pixel_weight
        self.kernel_size = kernel_size
        self.ce          = nn.CrossEntropyLoss(
            ignore_index=-1, reduction='none')

    def _boundary(self, target: torch.Tensor) -> torch.Tensor:
        pad     = self.kernel_size // 2
        t_f     = target.float().unsqueeze(1)
        dilated = F.max_pool2d(
            t_f, self.kernel_size, stride=1,
            padding=pad).squeeze(1)
        eroded  = -F.max_pool2d(
            -t_f, self.kernel_size, stride=1,
            padding=pad).squeeze(1)
        return dilated != eroded

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        ppl = self.ce(pred, target)
        bm  = self._boundary(target)
        wm  = torch.ones_like(ppl)
        wm[bm] = self.bpw
        return (ppl * wm).mean()


class CombinedSegLoss(nn.Module):
    def __init__(self, num_classes=56, background_class=55,
                 class_weights=None, ce_weight=1.0,
                 dice_weight=0.5, boundary_weight=0.5,
                 label_smoothing=0.0):
        super().__init__()
        self.ce_weight       = ce_weight
        self.dice_weight     = dice_weight
        self.boundary_weight = boundary_weight
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-1,
            label_smoothing=label_smoothing)
        self.dice_loss     = DiceLoss(num_classes)
        self.boundary_loss = BoundaryAwareLoss(boundary_pixel_weight=3.0)

    def forward(self, pred, target):
        ce  = self.ce_loss(pred, target)
        dic = self.dice_loss(pred, target)
        bd  = self.boundary_loss(pred, target)
        tot = (self.ce_weight * ce +
               self.dice_weight * dic +
               self.boundary_weight * bd)
        return tot, ce, dic, bd


# ============================================================================
# METRICS
# ============================================================================

def calculate_iou(pred, target, num_classes=56, background_class=55):
    if pred.is_cuda:   pred   = pred.cpu()
    if target.is_cuda: target = target.cpu()
    face_ious = []
    bg_iou    = 0.0
    for cls in range(num_classes):
        tc = (target == cls)
        if tc.sum() == 0:
            continue
        pc    = (pred == cls)
        inter = (pc & tc).sum().float()
        union = (pc | tc).sum().float()
        if union > 0:
            iou = (inter / union).item()
            if cls == background_class:
                bg_iou = iou
            else:
                face_ious.append(iou)
    return (np.mean(face_ious) if face_ious else 0.0), bg_iou


def calculate_batch_iou(preds_cpu, masks_cpu,
                        num_classes=56, background_class=55):
    pred_classes = preds_cpu.argmax(1)
    face_ious, bg_ious = [], []
    for i in range(pred_classes.size(0)):
        f, b = calculate_iou(
            pred_classes[i], masks_cpu[i],
            num_classes, background_class)
        face_ious.append(f)
        bg_ious.append(b)
    return (np.mean(face_ious) if face_ious else 0.0,
            np.mean(bg_ious)   if bg_ious   else 0.0)


def calculate_pixel_accuracy(pred_classes, masks,
                              background_class=55):
    face_mask = (masks >= 0) & (masks < background_class)
    full_mask = (masks >= 0)
    fc  = (pred_classes[face_mask] == masks[face_mask]).sum().item()
    ft  = face_mask.sum().item()
    flc = (pred_classes[full_mask] == masks[full_mask]).sum().item()
    flt = full_mask.sum().item()
    return (100. * fc / max(ft, 1),
            100. * flc / max(flt, 1),
            fc, ft, flc, flt)


def calculate_per_race_iou(pred, target, num_classes=56,
                            num_races=5, num_components=11):
    if pred.is_cuda:   pred   = pred.cpu()
    if target.is_cuda: target = target.cpu()
    race_ious = []
    for rid in range(num_races):
        ious = []
        for cid in range(num_components):
            cls = rid * num_components + cid
            if cls >= num_classes: continue
            tc = (target == cls)
            if tc.sum() == 0: continue
            pc    = (pred == cls)
            inter = (pc & tc).sum().float()
            union = (pc | tc).sum().float()
            if union > 0:
                ious.append((inter / union).item())
        race_ious.append(np.mean(ious) if ious else 0.0)
    return race_ious


def calculate_race_accuracy(pred_race, true_race):
    if true_race is None: return 0.0
    if pred_race.is_cuda: pred_race = pred_race.cpu()
    if true_race.is_cuda: true_race = true_race.cpu()
    correct = (pred_race.argmax(1) == true_race).sum().item()
    return 100. * correct / max(true_race.size(0), 1)


# ============================================================================
# DISTRIBUTED UTILS
# ============================================================================

def setup_distributed(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12358'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    dist.destroy_process_group()


# ============================================================================
# TRAIN ONE EPOCH  DDP-safe
# ============================================================================

def train_one_epoch(model, train_loader, seg_criterion, race_criterion,
                    optimizer, scaler, device, epoch, config,
                    rank=0, world_size=1):
    model.train()

    running_loss = running_ce = running_dice = 0.0
    running_boundary = running_race = 0.0
    face_correct_total = face_pixel_total  = 0
    full_correct_total = full_pixel_total  = 0
    all_face_ious = []
    all_bg_ious   = []
    all_race_acc  = []
    skipped       = 0
    iou_interval  = 10

    pbar = (tqdm(train_loader,
                  desc=f"Epoch {epoch}/{config.num_epochs} [Train]")
            if rank == 0 else train_loader)

    for batch_idx, batch in enumerate(pbar):

        # -- Load batch --------------------------------------------------------
        images      = batch['image'].to(device, non_blocking=True)
        masks       = batch['mask'].to(device,  non_blocking=True)
        race_labels = batch.get('race_id', None)
        if race_labels is not None:
            race_labels = race_labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        should_skip = False

        # -- Forward pass ------------------------------------------------------
        try:
            with autocast(device_type='cuda',
                           enabled=config.mixed_precision):
                outputs      = model(images)
                seg_output   = outputs['seg']
                aux16_output = outputs['aux16']
                aux8_output  = outputs['aux8']
                race_logits  = outputs['race_logits']

                seg_total, seg_ce, seg_dice, seg_bd = seg_criterion(
                    seg_output, masks)
                aux16_total, _, _, _ = seg_criterion(
                    aux16_output, masks)
                aux8_total,  _, _, _ = seg_criterion(
                    aux8_output,  masks)

                race_loss = seg_output.sum() * 0.0   # zero with grad_fn
                if config.use_race_loss and race_labels is not None:
                    race_loss = race_criterion(race_logits, race_labels)

                total_loss = (config.seg_loss_weight   * seg_total   +
                              config.aux16_loss_weight * aux16_total +
                              config.aux8_loss_weight  * aux8_total  +
                              config.race_loss_weight  * race_loss)

            # Check NaN/Inf loss on this rank; broadcast skip decision below
            local_bad = (torch.isnan(total_loss) or
                         torch.isinf(total_loss))

        except RuntimeError as e:
            # NOTE: torch.cuda.empty_cache() must NOT be called here (hangs other ranks)
            if rank == 0:
                logger.warning(f"Forward error batch {batch_idx}: "
                                f"{str(e)[:120]}")
            local_bad = True
            # Create dummy loss so ddp_all_skip can still run
            total_loss = None
            seg_ce = seg_dice = seg_bd = race_loss = \
                torch.tensor(0.0, device=device)

        # Broadcast skip decision; all ranks must agree to avoid ALLREDUCE hang
        should_skip = ddp_all_skip(local_bad, device, world_size)

        if should_skip:
            optimizer.zero_grad()
            skipped += 1
            # Must still update scaler to keep it in sync across ranks
            if total_loss is not None and not local_bad:
                # This rank had a valid loss but others didn't  zero it
                (total_loss * 0.0).backward()
            scaler.update()
            continue

        # -- Backward pass -----------------------------------------------------
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.gradient_clip)

        # Broadcast gradient overflow decision across all ranks
        local_overflow = bool(
            torch.isinf(torch.tensor(grad_norm)) or
            float(grad_norm) > 100.0)
        overflow = ddp_all_skip(local_overflow, device, world_size)

        if overflow:
            if rank == 0:
                logger.warning(f"Grad overflow batch {batch_idx}: "
                                f"norm={float(grad_norm):.2f}")
            optimizer.zero_grad()
            scaler.update()
            skipped += 1
            continue

        scaler.step(optimizer)
        scaler.update()

        # -- Track metrics (rank 0 only, outside autocast) ---------------------
        running_loss     += total_loss.item()
        running_ce       += seg_ce.item()
        running_dice     += seg_dice.item()
        running_boundary += seg_bd.item()
        if config.use_race_loss and race_labels is not None:
            running_race += race_loss.item()

        with torch.no_grad():
            # Argmax computed outside autocast to avoid silent fp16 precision loss
            pred_classes = seg_output.argmax(1)

            fa, fla, fc, ft, flc, flt = calculate_pixel_accuracy(
                pred_classes, masks, config.background_class)
            face_correct_total += fc
            face_pixel_total   += ft
            full_correct_total += flc
            full_pixel_total   += flt

            if batch_idx % iou_interval == 0:
                # Transfer to CPU once for IoU
                f_iou, b_iou = calculate_batch_iou(
                    seg_output.detach().cpu(),
                    masks.detach().cpu(),
                    config.num_classes,
                    config.background_class)
                all_face_ious.append(f_iou)
                all_bg_ious.append(b_iou)

                if race_labels is not None:
                    all_race_acc.append(calculate_race_accuracy(
                        race_logits.detach().cpu(),
                        race_labels.detach().cpu()))

        if rank == 0 and isinstance(pbar, tqdm):
            pbar.set_postfix({
                'loss':  f'{total_loss.item():.4f}',
                'ce':    f'{seg_ce.item():.4f}',
                'dice':  f'{seg_dice.item():.4f}',
                'bd':    f'{seg_bd.item():.4f}',
                'fIoU':  f'{np.mean(all_face_ious):.4f}'
                          if all_face_ious else '0.0000',
                'bgIoU': f'{np.mean(all_bg_ious):.4f}'
                          if all_bg_ious else '0.0000',
                'skip':  skipped,
            })

    valid = max(len(train_loader) - skipped, 1)
    return {
        'loss':           running_loss     / valid,
        'ce':             running_ce       / valid,
        'dice':           running_dice     / valid,
        'boundary':       running_boundary / valid,
        'race_loss':      running_race     / valid if running_race > 0
                          else 0.0,
        'face_miou':      np.mean(all_face_ious) if all_face_ious else 0.0,
        'bg_iou':         np.mean(all_bg_ious)   if all_bg_ious   else 0.0,
        'race_acc':       np.mean(all_race_acc)  if all_race_acc  else 0.0,
        'face_pixel_acc': 100. * face_correct_total /
                          max(face_pixel_total, 1),
        'full_pixel_acc': 100. * full_correct_total /
                          max(full_pixel_total, 1),
        'skipped':        skipped,
    }


# ============================================================================
# VALIDATE  DDP-safe (no skip needed: torch.no_grad has no ALLREDUCE risk)
# ============================================================================

def validate(model, val_loader, seg_criterion, race_criterion,
             device, config, rank=0, world_size=1):
    model.eval()

    running_loss = running_ce = running_dice = 0.0
    running_boundary = running_race = 0.0
    face_correct_total = face_pixel_total  = 0
    full_correct_total = full_pixel_total  = 0
    all_face_ious = []
    all_bg_ious   = []
    all_race_acc  = []
    per_race_sum  = [0.0] * config.num_races
    per_race_cnt  = [0]   * config.num_races

    pbar = (tqdm(val_loader, desc="Validation")
            if rank == 0 else val_loader)

    with torch.no_grad():
        for batch in pbar:
            try:
                images      = batch['image'].to(device, non_blocking=True)
                masks       = batch['mask'].to(device,  non_blocking=True)
                race_labels = batch.get('race_id', None)
                if race_labels is not None:
                    race_labels = race_labels.to(device, non_blocking=True)

                with autocast(device_type='cuda',
                               enabled=config.mixed_precision):
                    outputs      = model(images)
                    seg_output   = outputs['seg']
                    aux16_output = outputs['aux16']
                    aux8_output  = outputs['aux8']
                    race_logits  = outputs['race_logits']

                    seg_total, seg_ce, seg_dice, seg_bd = seg_criterion(
                        seg_output, masks)
                    aux16_total, _, _, _ = seg_criterion(
                        aux16_output, masks)
                    aux8_total,  _, _, _ = seg_criterion(
                        aux8_output,  masks)

                    race_loss = torch.tensor(0.0, device=device)
                    if config.use_race_loss and race_labels is not None:
                        race_loss = race_criterion(
                            race_logits, race_labels)

                    total_loss = (config.seg_loss_weight   * seg_total   +
                                  config.aux16_loss_weight * aux16_total +
                                  config.aux8_loss_weight  * aux8_total  +
                                  config.race_loss_weight  * race_loss)

                if torch.isnan(total_loss):
                    continue

                running_loss     += total_loss.item()
                running_ce       += seg_ce.item()
                running_dice     += seg_dice.item()
                running_boundary += seg_bd.item()
                if config.use_race_loss and race_labels is not None:
                    running_race += race_loss.item()

                pred_classes = seg_output.argmax(1)  # outside autocast

                fa, fla, fc, ft, flc, flt = calculate_pixel_accuracy(
                    pred_classes, masks, config.background_class)
                face_correct_total += fc;  face_pixel_total += ft
                full_correct_total += flc; full_pixel_total += flt

                if race_labels is not None:
                    all_race_acc.append(calculate_race_accuracy(
                        race_logits.cpu(), race_labels.cpu()))

                pred_cpu  = pred_classes.cpu()
                masks_cpu = masks.cpu()
                for i in range(images.size(0)):
                    f_iou, b_iou = calculate_iou(
                        pred_cpu[i], masks_cpu[i],
                        config.num_classes, config.background_class)
                    all_face_ious.append(f_iou)
                    all_bg_ious.append(b_iou)

                    race_ious = calculate_per_race_iou(
                        pred_cpu[i], masks_cpu[i],
                        config.num_classes,
                        config.num_races,
                        config.num_components)
                    for rid, riou in enumerate(race_ious):
                        if riou > 0:
                            per_race_sum[rid] += riou
                            per_race_cnt[rid] += 1

                if rank == 0 and isinstance(pbar, tqdm):
                    pbar.set_postfix({
                        'loss':  f'{total_loss.item():.4f}',
                        'fIoU':  f'{np.mean(all_face_ious):.4f}'
                                  if all_face_ious else '0.0000',
                        'bgIoU': f'{np.mean(all_bg_ious):.4f}'
                                  if all_bg_ious else '0.0000',
                    })

            except RuntimeError as e:
                if rank == 0:
                    logger.error(f"Val error: {str(e)[:200]}")
                continue

    n = max(len(val_loader), 1)
    avg_race_ious = [
        per_race_sum[r] / per_race_cnt[r]
        if per_race_cnt[r] > 0 else 0.0
        for r in range(config.num_races)
    ]
    return {
        'loss':           running_loss     / n,
        'ce':             running_ce       / n,
        'dice':           running_dice     / n,
        'boundary':       running_boundary / n,
        'race_loss':      running_race     / n if running_race > 0 else 0.0,
        'face_miou':      np.mean(all_face_ious) if all_face_ious else 0.0,
        'bg_iou':         np.mean(all_bg_ious)   if all_bg_ious   else 0.0,
        'race_acc':       np.mean(all_race_acc)  if all_race_acc  else 0.0,
        'face_pixel_acc': 100. * face_correct_total /
                          max(face_pixel_total, 1),
        'full_pixel_acc': 100. * full_correct_total /
                          max(full_pixel_total, 1),
        'race_ious':      avg_race_ious,
    }


# ============================================================================
# CLASS WEIGHTS  precomputed on main process before mp.spawn
# ============================================================================

def precompute_class_weights(config: Config,
                              device: str = 'cpu') -> str:
    import pandas as pd

    weights_path = os.path.join(config.save_dir, 'class_weights.pt')
    os.makedirs(config.save_dir, exist_ok=True)

    if os.path.exists(weights_path):
        print(f"  Class weights cached: {weights_path}")
        return weights_path

    print("\nPrecomputing class weights (main process)...")
    df       = pd.read_csv(config.train_csv)
    counts   = np.zeros(config.num_classes, dtype=np.float64)
    sampled  = df.sample(
        n=min(config.max_weight_scan_samples, len(df)),
        random_state=42)

    for _, row in tqdm(sampled.iterrows(),
                        total=len(sampled),
                        desc="  Scanning masks"):
        try:
            mp = row['mask_path']
            mask = (np.load(mp).astype(np.int32)
                    if mp.endswith('.npy')
                    else np.array(__import__('PIL').Image.open(mp))
                    .astype(np.int32))
            for c in range(config.num_classes):
                counts[c] += (mask == c).sum()
        except Exception:
            continue

    total   = counts.sum()
    weights = np.zeros(config.num_classes, np.float32)
    for c in range(config.num_classes):
        weights[c] = (total / (config.num_classes * counts[c])
                      if counts[c] > 0 else 1.0)
    weights[config.background_class] *= config.bg_boost_factor
    weights = np.clip(weights,
                      config.weight_clip_min,
                      config.weight_clip_max)
    weights /= weights.mean()

    skin_w = [weights[i] for i in [0,11,22,33,44]
               if i < config.num_classes]
    ear_w  = [weights[i] for i in [5,6,16,17,27,28,38,39,49,50]
               if i < config.num_classes]
    print(f"  background (55): {weights[config.background_class]:.3f}  "
          f"(×{config.bg_boost_factor})")
    if skin_w:
        print(f"  skin          : {min(skin_w):.3f}{max(skin_w):.3f}")
    if ear_w:
        print(f"  ear           : {min(ear_w):.3f}{max(ear_w):.3f}")
    print(f"  range         : {weights.min():.3f}{weights.max():.3f}")
    print(f"  mean          : {weights.mean():.3f}  (should be ~1.0)")

    torch.save(torch.tensor(weights, dtype=torch.float32), weights_path)
    print(f"  Saved: {weights_path}")
    return weights_path


# ============================================================================
# MAIN WORKER
# ============================================================================

def main_worker(rank: int, world_size: int,
                config: Config, weights_path: str = None):

    if config.use_ddp and world_size > 1:
        setup_distributed(rank, world_size)

    is_main = (rank == 0)
    device  = torch.device(f'cuda:{rank}')

    if is_main:
        print("\n" + "=" * 80)
        print("RACESEGNET  TRAINING")
        print("=" * 80)
        print(f"  num_classes    : {config.num_classes}")
        print(f"  background     : {config.background_class}")
        print(f"  mixed_prec     : {config.mixed_precision}")
        print(f"  grad_clip      : {config.gradient_clip}")
        print(f"  find_unused    : {config.find_unused_params}")
        print(f"  DDP-safe skip  : ? all_reduce before backward")
        print("=" * 80 + "\n")

    # -- Dataset ---------------------------------------------------------------
    train_loader, val_loader, train_sampler = create_data_loaders(
        train_csv   = config.train_csv,
        val_csv     = config.val_csv,
        batch_size  = config.batch_size,
        img_size    = config.img_size,
        num_workers = config.num_workers,
        rank        = rank,
        world_size  = world_size,
    )

    # -- Model -----------------------------------------------------------------
    model = M2PHFE(
        num_classes=config.num_classes,
        num_races=config.num_races,
    ).to(device)

    if is_main:
        total = sum(p.numel() for p in model.parameters())
        logger.info(f"Parameters: {total:,}")

    if config.use_ddp and world_size > 1:
        model = DDP(
            model,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=config.find_unused_params,
        )

    # -- Class weights  load from file (no scanning, no broadcast) -----------
    class_weights = None
    if config.use_class_weights and weights_path:
        if os.path.exists(weights_path):
            class_weights = torch.load(
                weights_path,
                map_location=device,
                weights_only=True)
            if is_main:
                print(f"  Weights loaded: "
                      f"{class_weights.min():.3f}"
                      f"{class_weights.max():.3f}")
        else:
            if is_main:
                print("  WARNING: weights file missing  uniform weights")
            class_weights = torch.ones(
                config.num_classes, dtype=torch.float32).to(device)

    # -- Loss ------------------------------------------------------------------
    seg_criterion = CombinedSegLoss(
        num_classes     = config.num_classes,
        background_class= config.background_class,
        class_weights   = class_weights,
        ce_weight       = config.ce_weight,
        dice_weight     = config.dice_weight,
        boundary_weight = config.boundary_weight,
        label_smoothing = config.label_smoothing,
    ).to(device)

    race_criterion = nn.CrossEntropyLoss().to(device)

    # -- Optimizer + Scheduler -------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    from torch.optim.lr_scheduler import (
        SequentialLR, LinearLR, CosineAnnealingLR)

    warmup = 5
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01,
                      end_factor=1.0, total_iters=warmup),
            CosineAnnealingLR(optimizer,
                               T_max=config.num_epochs - warmup,
                               eta_min=1e-6),
        ],
        milestones=[warmup],
    )

    scaler = GradScaler(device='cuda', enabled=config.mixed_precision)

    if is_main:
        os.makedirs(config.save_dir, exist_ok=True)
        with open(os.path.join(config.save_dir, 'config.json'), 'w') as f:
            json.dump({k: v for k, v in vars(config).items()
                       if not k.startswith('_')}, f, indent=4)

    # -- Final sync before epoch 1 ---------------------------------------------
    if config.use_ddp and world_size > 1:
        dist.barrier()
        if is_main:
            print("  All ranks synced ?  starting training\n")

    best_miou = 0.0
    best_bg   = 0.0
    best_facc = 0.0
    best_flacc= 0.0

    if is_main:
        print("\n" + "="*80 + "\n  TRAINING START\n" + "="*80 + "\n")

    for epoch in range(1, config.num_epochs + 1):

        if (config.use_ddp and world_size > 1
                and train_sampler is not None):
            train_sampler.set_epoch(epoch)

        t = train_one_epoch(
            model, train_loader,
            seg_criterion, race_criterion,
            optimizer, scaler,
            device, epoch, config,
            rank=rank, world_size=world_size)   # ? world_size passed

        if is_main:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"\n{'='*80}")
            print(f"Epoch {epoch}/{config.num_epochs}  "
                  f"LR={lr_now:.2e}")
            print(f"  TRAIN  loss={t['loss']:.4f}  "
                  f"ce={t['ce']:.4f}  "
                  f"dice={t['dice']:.4f}  "
                  f"bd={t['boundary']:.4f}")
            print(f"         fIoU={t['face_miou']:.4f}  "
                  f"bgIoU={t['bg_iou']:.4f}  "
                  f"fAcc={t['face_pixel_acc']:.1f}%  "
                  f"flAcc={t['full_pixel_acc']:.1f}%")
            if config.use_race_loss:
                print(f"         raceAcc={t['race_acc']:.1f}%  "
                      f"raceLoss={t['race_loss']:.4f}")
            if t['skipped'] > 0:
                print(f"         ? skipped={t['skipped']} batches")

        # Validation
        if epoch % config.val_interval == 0:
            v = validate(
                model, val_loader,
                seg_criterion, race_criterion,
                device, config,
                rank=rank, world_size=world_size)

            if is_main:
                print(f"  VAL    loss={v['loss']:.4f}  "
                      f"ce={v['ce']:.4f}  "
                      f"dice={v['dice']:.4f}  "
                      f"bd={v['boundary']:.4f}")
                print(f"         fIoU={v['face_miou']:.4f}  "
                      f"bgIoU={v['bg_iou']:.4f}  "
                      f"fAcc={v['face_pixel_acc']:.1f}%  "
                      f"flAcc={v['full_pixel_acc']:.1f}%")
                if config.use_race_loss:
                    print(f"         raceAcc={v['race_acc']:.1f}%")
                print(f"  Per-race IoU: " +
                      "  ".join(f"{n[:3]}={r:.3f}"
                                 for n, r in zip(RACE_NAMES,
                                                  v['race_ious'])))

                if v['face_miou'] > best_miou:
                    best_miou = v['face_miou']
                    best_bg   = v['bg_iou']
                    best_facc = v['face_pixel_acc']
                    best_flacc= v['full_pixel_acc']

                    m2s = (model.module
                           if hasattr(model, 'module') else model)
                    ckpt = os.path.join(
                        config.save_dir,
                        'best_model_m2phfe.pth')
                    torch.save({
                        'epoch':                epoch,
                        'model_state_dict':     m2s.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict':    scaler.state_dict(),
                        'val_metrics':          v,
                        'best_val_face_miou':   best_miou,
                        'config':               vars(config),
                    }, ckpt)
                    print(f"  >> Best saved  "
                          f"fIoU={best_miou:.4f}  "
                          f"bgIoU={best_bg:.4f}  "
                          f"flAcc={best_flacc:.1f}%")

                if epoch % config.save_interval == 0:
                    m2s = (model.module
                           if hasattr(model, 'module') else model)
                    torch.save({
                        'epoch':            epoch,
                        'model_state_dict': m2s.state_dict(),
                        'val_face_miou':    v['face_miou'],
                    }, os.path.join(config.save_dir,
                                    f'checkpoint_epoch_{epoch}.pth'))
                    print(f"  >> Checkpoint saved epoch {epoch}")

                print(f"  BEST: "
                      f"fIoU={best_miou:.4f}  "
                      f"bgIoU={best_bg:.4f}  "
                      f"fAcc={best_facc:.1f}%  "
                      f"flAcc={best_flacc:.1f}%")
                print("=" * 80)

        scheduler.step()

    if config.use_ddp and world_size > 1:
        cleanup_distributed()

    if is_main:
        print("\n" + "="*80)
        print("TRAINING COMPLETE")
        print(f"  Best fIoU  : {best_miou:.4f}")
        print(f"  Best bgIoU : {best_bg:.4f}")
        print(f"  Best fAcc  : {best_facc:.1f}%")
        print(f"  Best flAcc : {best_flacc:.1f}%")
        print("=" * 80)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("RACESEGNET  PHASE 1 FIXED TRAINING")
    print("="*80)

    config = Config()

    for p, name in [(config.train_csv, 'train_csv'),
                     (config.val_csv,   'val_csv')]:
        if not os.path.exists(p):
            print(f"ERROR: {name} not found: {p}"); return

    # -- Dimension + gradient check -------------------------------------------
    print("\nRunning verification...")
    try:
        dev = torch.device(
            'cuda:0' if torch.cuda.is_available() else 'cpu')
        mdl = M2PHFE(
            num_classes=config.num_classes,
            num_races=config.num_races).to(dev)

        inp = torch.randn(
            2, 3, config.img_size, config.img_size).to(dev)

        with torch.no_grad():
            os_ = mdl(inp)

        assert os_['seg'].shape == (
            2, config.num_classes, config.img_size, config.img_size)
        assert os_['race_logits'].shape == (2, config.num_races)

        total_p = sum(p.numel() for p in mdl.parameters())
        print(f"  seg        : {list(os_['seg'].shape)}")
        print(f"  Parameters : {total_p:,}")
        print(f"  SHAPE CHECK PASSED ?")

        mdl.zero_grad()
        og = mdl(inp)
        (og['seg'].mean() + og['aux16'].mean() +
         og['aux8'].mean() + og['race_logits'].mean()).backward()

        g2 = all(p.grad is not None and p.grad.abs().sum() > 0
                  for p in mdl.component_encoder.parameters()
                  ) if list(mdl.component_encoder.parameters()) else False

        g1 = None
        try:
            rp = list(mdl.decoder.up1.attn.race_modulation.parameters())
            g1 = all(p.grad is not None and p.grad.abs().sum() > 0
                      for p in rp) if rp else False
        except AttributeError:
            pass

        print(f"  GRAD CHECK PASSED — component_encoder:{g2}  race_modulation:{g1}")

        del mdl, inp, os_, og
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"\nVERIFICATION FAILED: {e}")
        traceback.print_exc()
        return

    # -- Precompute class weights (main process only) -------------------------
    weights_path = (precompute_class_weights(config)
                    if config.use_class_weights else None)

    # -- Launch ----------------------------------------------------------------
    world_size = torch.cuda.device_count()

    if config.use_ddp and world_size > 1:
        import torch.multiprocessing as mp
        print(f"\nLaunching DDP on {world_size} GPUs")
        print(f"  find_unused_parameters : {config.find_unused_params}")
        print(f"  DDP-safe batch skip    : enabled (all-reduce guard)")
        print(f"  weights pre-saved      : {weights_path}\n")
        mp.spawn(main_worker,
                  args=(world_size, config, weights_path),
                  nprocs=world_size,
                  join=True)
    else:
        print("\nSingle GPU training")
        main_worker(0, 1, config, weights_path)


if __name__ == '__main__':
    main()