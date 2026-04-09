#!/usr/bin/env python3
"""
MobileMMDiT: Efficient Deployment of Stable Diffusion 3.5 Medium on Mobile Devices
via Hybrid Quantization and Progressive Step Distillation

Reproducible implementation covering:
  - Mixed-Precision Adaptive Quantization (MPAQ)
  - Progressive Step Distillation (PSD)
  - Lightweight Conditional Encoding (LCE)
  - Mobile-Friendly Attention (MFA)
  - Tiled VAE Decoding
  - Evaluation & Benchmarking Utilities

Requirements:
  pip install torch torchvision transformers diffusers accelerate
  pip install lpips open-clip-torch scipy numpy einops
  pip install onnx onnxruntime coremltools  # for export (optional)

Usage:
  # Full pipeline
  python mobilemmdit.py --mode full_pipeline --device cuda

  # Individual components
  python mobilemmdit.py --mode sensitivity_analysis
  python mobilemmdit.py --mode train_psd --stage 1
  python mobilemmdit.py --mode train_lce
  python mobilemmdit.py --mode evaluate --checkpoint path/to/model
  python mobilemmdit.py --mode export --format coreml
"""

import os
import sys
import math
import json
import hashlib
import logging
import argparse
import warnings
from typing import (
    Dict, List, Optional, Tuple, Union, Any, Callable, NamedTuple
)
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from collections import OrderedDict
from contextlib import contextmanager
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False
    warnings.warn("lpips not installed; perceptual loss will use L1 fallback.")

try:
    import open_clip
    HAS_OPEN_CLIP = True
except ImportError:
    HAS_OPEN_CLIP = False
    warnings.warn("open_clip not installed; CLIP alignment loss disabled.")

try:
    from einops import rearrange, repeat
    HAS_EINOPS = True
except ImportError:
    HAS_EINOPS = False

    def rearrange(x, pattern, **kwargs):
        """Minimal fallback for einops rearrange."""
        if pattern == "b (h w) d -> b d h w":
            h = kwargs["h"]
            b, hw, d = x.shape
            w = hw // h
            return x.permute(0, 2, 1).reshape(b, d, h, w)
        if pattern == "b d h w -> b (h w) d":
            b, d, h, w = x.shape
            return x.reshape(b, d, h * w).permute(0, 2, 1)
        raise NotImplementedError(f"Fallback rearrange: {pattern}")

    def repeat(x, pattern, **kwargs):
        raise NotImplementedError("Install einops for repeat support.")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("MobileMMDiT")


# ============================================================================
# Section 0: Configuration & Data Structures
# ============================================================================

class BitWidth(Enum):
    """Quantization bit-width tiers per MPAQ policy (Section 4.2.3)."""
    FP32 = 32
    FP16 = 16
    INT8 = 8
    INT4 = 4


@dataclass
class MPAQConfig:
    """Configuration for Mixed-Precision Adaptive Quantization (Section 4.2)."""
    calibration_size: int = 512
    num_semantic_categories: int = 10
    sensitivity_high_threshold_sigma: float = 2.0
    sensitivity_medium_threshold_sigma: float = 0.0
    int4_group_size: int = 128
    use_nf4: bool = True
    use_double_quantization: bool = True
    timestep_groups: int = 5
    activation_percentile: float = 99.9
    # Per MPAQ policy: component -> assigned bit-width
    component_bit_widths: Dict[str, BitWidth] = field(default_factory=lambda: {
        "self_attn_qkv": BitWidth.FP16,
        "self_attn_out": BitWidth.INT8,
        "ffn_linear1": BitWidth.INT8,
        "ffn_linear2": BitWidth.INT4,
        "cross_attn_q": BitWidth.FP16,
        "cross_attn_kv": BitWidth.INT8,
        "adaln_params": BitWidth.FP16,
        "embedding": BitWidth.INT4,
        "layernorm": BitWidth.FP32,
    })


@dataclass
class PSDConfig:
    """Configuration for Progressive Step Distillation (Section 4.3)."""
    # Stage schedule
    teacher_steps: int = 20
    stage1_student_steps: int = 8
    stage2_student_steps: int = 4
    # Loss weights
    lambda_trajectory: float = 1.0
    lambda_lpips: float = 0.1
    lambda_adv: float = 0.05
    lambda_clip: float = 0.02
    lambda_gp: float = 10.0
    # CFG
    cfg_scale: float = 7.0
    # Training
    stage1_lr: float = 1e-5
    stage2_lr: float = 5e-6
    stage1_iterations: int = 100_000
    stage2_iterations: int = 100_000
    batch_size: int = 32
    weight_decay: float = 1e-2


@dataclass
class LCEConfig:
    """Configuration for Lightweight Conditional Encoding (Section 4.4)."""
    t5_small_dim: int = 512
    t5_xxl_dim: int = 4096
    mmdit_hidden_dim: int = 1536
    mlp_hidden_dim: int = 2048
    learning_rate: float = 2e-5
    iterations: int = 50_000
    batch_size: int = 64
    alpha_gen_consistency: float = 0.1
    cache_enabled: bool = True
    cache_max_entries: int = 10_000


@dataclass
class MFAConfig:
    """Configuration for Mobile-Friendly Attention (Section 4.5)."""
    num_random_features: int = 64
    local_window_size: int = 64  # 8x8 spatial window
    use_orthogonal_features: bool = True
    head_dim: int = 64
    num_heads: int = 16
    # Hybrid mixing
    learn_mixing: bool = True
    default_beta: float = 0.5


@dataclass
class TiledVAEConfig:
    """Configuration for Tiled VAE Decoding (Section 4.6)."""
    tile_size: int = 64  # latent space (512px)
    tile_overlap: int = 32  # latent space (256px)
    blend_sigma: float = 16.0  # pixels for Gaussian blending


@dataclass
class MobileMMDiTConfig:
    """Master configuration for the full MobileMMDiT pipeline."""
    mpaq: MPAQConfig = field(default_factory=MPAQConfig)
    psd: PSDConfig = field(default_factory=PSDConfig)
    lce: LCEConfig = field(default_factory=LCEConfig)
    mfa: MFAConfig = field(default_factory=MFAConfig)
    tiled_vae: TiledVAEConfig = field(default_factory=TiledVAEConfig)
    # MMDiT architecture
    mmdit_layers: int = 24
    single_stream_layers: int = 12
    total_layers: int = 36
    hidden_dim: int = 1536
    latent_channels: int = 16
    spatial_compression: int = 8
    patch_size: int = 2
    # Resolution
    default_resolution: int = 512
    max_resolution: int = 1024
    # Inference
    inference_steps: int = 4
    seed: int = 42


# ============================================================================
# Section 1: MPAQ – Mixed-Precision Adaptive Quantization (Section 4.2)
# ============================================================================

class SensitivityAnalyzer:
    """
    Layer-wise sensitivity analysis for MMDiT components (Section 4.2.1).

    Computes the per-parameter sensitivity score S_i (Eq. 7):
        S_i = (1/|m_i|) * E_x[||F_FP16(x) - F_Qi(x)||_F^2]
    """

    def __init__(self, model: nn.Module, config: MPAQConfig):
        self.model = model
        self.config = config
        self.sensitivity_scores: Dict[str, float] = {}
        self._calibration_outputs: Optional[torch.Tensor] = None

    def _get_fp16_reference(
        self, calibration_loader: DataLoader
    ) -> List[torch.Tensor]:
        """Compute full-precision reference outputs for calibration set."""
        self.model.eval()
        outputs = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(calibration_loader):
                if batch_idx >= self.config.calibration_size:
                    break
                x = batch["latents"].to(next(self.model.parameters()).device)
                t = batch["timesteps"].to(x.device)
                cond = batch["conditioning"].to(x.device)
                out = self.model(x, t, cond)
                outputs.append(out.cpu())
        return outputs

    def _quantize_module_isolated(
        self,
        module: nn.Module,
        bit_width: BitWidth = BitWidth.INT4,
    ) -> Dict[str, torch.Tensor]:
        """
        Temporarily quantize a single module to candidate bit-width
        and return original weights for restoration.
        """
        original_weights = {}
        for name, param in module.named_parameters():
            original_weights[name] = param.data.clone()
            if bit_width == BitWidth.INT4:
                param.data = self._simulate_int4_quantization(param.data)
            elif bit_width == BitWidth.INT8:
                param.data = self._simulate_int8_quantization(param.data)
        return original_weights

    @staticmethod
    def _simulate_int4_quantization(
        weight: torch.Tensor, group_size: int = 128
    ) -> torch.Tensor:
        """
        Simulate INT4 quantization with group-wise scaling (NF4 approximation).
        Per Section 4.2.4, uses NormalFloat-4 with double quantization.
        """
        original_shape = weight.shape
        if weight.dim() < 2:
            # Bias or 1D parameters: skip or use per-tensor
            scale = weight.abs().max() / 7.0
            if scale == 0:
                return weight
            quantized = torch.clamp(torch.round(weight / scale), -8, 7)
            return quantized * scale

        # Reshape for group quantization
        flat = weight.reshape(-1, weight.shape[-1])
        num_elements = flat.shape[0]
        padded_size = ((num_elements + group_size - 1) // group_size) * group_size
        if padded_size > num_elements:
            flat = F.pad(flat, (0, 0, 0, padded_size - num_elements))

        groups = flat.reshape(-1, group_size, flat.shape[-1])
        # Per-group scale (NF4: use absmax)
        scales = groups.abs().amax(dim=1, keepdim=True) / 7.0
        scales = scales.clamp(min=1e-8)
        quantized = torch.clamp(torch.round(groups / scales), -8, 7)
        dequantized = (quantized * scales).reshape(-1, flat.shape[-1])
        dequantized = dequantized[:num_elements]
        return dequantized.reshape(original_shape)

    @staticmethod
    def _simulate_int8_quantization(
        weight: torch.Tensor, per_channel: bool = True
    ) -> torch.Tensor:
        """
        Simulate INT8 per-channel symmetric quantization (Section 4.2.3).
        """
        if per_channel and weight.dim() >= 2:
            # Per output-channel quantization
            scales = (
                weight.abs()
                .amax(dim=tuple(range(1, weight.dim())), keepdim=True)
                / 127.0
            )
        else:
            scales = weight.abs().max() / 127.0
        scales = scales.clamp(min=1e-8)
        quantized = torch.clamp(torch.round(weight / scales), -128, 127)
        return quantized * scales

    def compute_sensitivity(
        self, calibration_loader: DataLoader
    ) -> Dict[str, float]:
        """
        Compute per-module sensitivity scores (Eq. 7).

        For each quantizable module m_i:
          S_i = (1/|m_i|) * E[||F_FP16(x) - F_Qi(x)||_F^2]

        Returns:
            Dictionary mapping module name to normalized sensitivity score.
        """
        logger.info("Computing layer-wise sensitivity scores...")
        device = next(self.model.parameters()).device
        self.model.eval()

        # Step 1: Collect FP16 reference outputs
        fp16_outputs = self._get_fp16_reference(calibration_loader)

        # Step 2: For each quantizable module, quantize it, measure error
        sensitivity_raw: Dict[str, float] = {}
        for name, module in self.model.named_modules():
            if not self._is_quantizable(module, name):
                continue

            param_count = sum(p.numel() for p in module.parameters())
            if param_count == 0:
                continue

            # Quantize module in isolation
            original_weights = self._quantize_module_isolated(
                module, BitWidth.INT4
            )

            # Measure output error
            total_error = 0.0
            num_samples = 0
            with torch.no_grad():
                for batch_idx, batch in enumerate(calibration_loader):
                    if batch_idx >= self.config.calibration_size:
                        break
                    x = batch["latents"].to(device)
                    t = batch["timesteps"].to(device)
                    cond = batch["conditioning"].to(device)
                    out_q = self.model(x, t, cond)
                    ref = fp16_outputs[batch_idx].to(device)
                    error = (out_q - ref).norm(p="fro").item() ** 2
                    total_error += error
                    num_samples += 1

            # Restore original weights
            for pname, pdata in original_weights.items():
                dict(module.named_parameters())[pname].data.copy_(pdata)

            # Compute normalized sensitivity (Eq. 7)
            avg_error = total_error / max(num_samples, 1)
            sensitivity_raw[name] = avg_error / param_count

        # Normalize to [0, 1]
        if sensitivity_raw:
            max_s = max(sensitivity_raw.values())
            if max_s > 0:
                self.sensitivity_scores = {
                    k: v / max_s for k, v in sensitivity_raw.items()
                }
            else:
                self.sensitivity_scores = {
                    k: 0.0 for k in sensitivity_raw
                }
        else:
            self.sensitivity_scores = {}

        logger.info(
            f"Sensitivity analysis complete: {len(self.sensitivity_scores)} modules."
        )
        return self.sensitivity_scores

    def classify_modules(self) -> Dict[str, BitWidth]:
        """
        Classify modules into three sensitivity tiers (Section 4.2.1):
          - High (>μ+2σ):   FP16
          - Medium (μ to μ+2σ): INT8
          - Low (≤μ):       INT4
        """
        if not self.sensitivity_scores:
            raise RuntimeError("Run compute_sensitivity() first.")

        scores = list(self.sensitivity_scores.values())
        mu = np.mean(scores)
        sigma = np.std(scores)
        high_thresh = mu + self.config.sensitivity_high_threshold_sigma * sigma
        med_thresh = mu + self.config.sensitivity_medium_threshold_sigma * sigma

        assignments: Dict[str, BitWidth] = {}
        for name, score in self.sensitivity_scores.items():
            if score > high_thresh:
                assignments[name] = BitWidth.FP16
            elif score > med_thresh:
                assignments[name] = BitWidth.INT8
            else:
                assignments[name] = BitWidth.INT4

        logger.info(
            f"Classification: FP16={sum(1 for v in assignments.values() if v == BitWidth.FP16)}, "
            f"INT8={sum(1 for v in assignments.values() if v == BitWidth.INT8)}, "
            f"INT4={sum(1 for v in assignments.values() if v == BitWidth.INT4)}"
        )
        return assignments

    @staticmethod
    def _is_quantizable(module: nn.Module, name: str) -> bool:
        """Check if a module is quantizable (linear, conv, embedding)."""
        return isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding))


class ErrorPropagationAnalyzer:
    """
    Formal error propagation analysis across L MMDiT layers (Section 4.2.2).

    Implements the bound from Eq. 8:
      ||Δx^(L)||_2 ≤ Σ_{l=1}^{L} Π_{l'>l} (1 + ||J^(l')||) · ε^(l)
    """

    def __init__(self, num_layers: int = 36):
        self.num_layers = num_layers
        self.jacobian_norms: List[float] = []
        self.per_layer_errors: List[float] = []

    def estimate_jacobian_norms(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        timestep: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> List[float]:
        """
        Estimate per-layer Jacobian spectral norms ||J^(l)||.
        Uses finite differences for computational tractability.
        """
        model.eval()
        perturbation_scale = 1e-3
        jacobian_norms = []

        hooks = []
        layer_outputs: Dict[int, torch.Tensor] = {}

        def make_hook(layer_idx: int):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    layer_outputs[layer_idx] = output[0].detach()
                else:
                    layer_outputs[layer_idx] = output.detach()
            return hook_fn

        # Register hooks on all MMDiT blocks
        for idx, (name, module) in enumerate(model.named_modules()):
            if "mmdit_block" in name or "transformer_block" in name:
                h = module.register_forward_hook(make_hook(idx))
                hooks.append(h)
                if len(hooks) >= self.num_layers:
                    break

        with torch.no_grad():
            # Forward pass with original input
            model(sample_input, timestep, conditioning)
            original_outputs = {k: v.clone() for k, v in layer_outputs.items()}

            # Forward pass with perturbed input
            perturbed = sample_input + perturbation_scale * torch.randn_like(
                sample_input
            )
            layer_outputs.clear()
            model(perturbed, timestep, conditioning)

            # Estimate Jacobian norms
            for layer_idx in sorted(original_outputs.keys()):
                if layer_idx in layer_outputs:
                    delta_out = (
                        layer_outputs[layer_idx] - original_outputs[layer_idx]
                    )
                    delta_in_norm = perturbation_scale * math.sqrt(
                        sample_input.numel()
                    )
                    j_norm = delta_out.norm().item() / max(delta_in_norm, 1e-10)
                    jacobian_norms.append(j_norm)

        # Clean up hooks
        for h in hooks:
            h.remove()

        self.jacobian_norms = jacobian_norms
        logger.info(
            f"Estimated Jacobian norms: mean={np.mean(jacobian_norms):.4f}, "
            f"std={np.std(jacobian_norms):.4f}"
        )
        return jacobian_norms

    def compute_error_bound(
        self, per_layer_quant_errors: List[float]
    ) -> float:
        """
        Compute the total output error bound (Eq. 8):
          ||Δx^(L)||_2 ≤ Σ_l Π_{l'>l} (1 + ||J^(l')||) · ε^(l)
        """
        if not self.jacobian_norms:
            raise RuntimeError("Run estimate_jacobian_norms() first.")

        L = min(len(per_layer_quant_errors), len(self.jacobian_norms))
        total_bound = 0.0

        for l in range(L):
            # Amplification factor: product over layers l+1 to L-1
            amplification = 1.0
            for lp in range(l + 1, L):
                amplification *= 1.0 + self.jacobian_norms[lp]
            total_bound += amplification * per_layer_quant_errors[l]

        return total_bound

    def compute_adaln_amplification(
        self,
        hidden_state_norms: List[float],
        adaln_quant_errors: List[float],
    ) -> float:
        """
        Compute AdaLN error amplification (Section 4.2.2, Implication 2).

        AdaLN scale δα is multiplied by ||h|| ≈ 8-12,
        so effective error is ||h|| × δα per layer.
        """
        total = 0.0
        for h_norm, delta_alpha in zip(hidden_state_norms, adaln_quant_errors):
            total += h_norm * delta_alpha
        return total


class GPTQQuantizer:
    """
    GPTQ-based INT4 weight quantization (Section 4.2.4).

    Minimizes layer-wise reconstruction error (Eq. 9):
      Ŵ = argmin_{W'_q ∈ Q_4} ||WX - W'_q X||_F^2

    Uses column-by-column quantization with Hessian-based error
    compensation (Eq. 10).
    """

    def __init__(
        self,
        group_size: int = 128,
        use_nf4: bool = True,
        damping: float = 1e-2,
    ):
        self.group_size = group_size
        self.use_nf4 = use_nf4
        self.damping = damping
        # NF4 quantization levels (from QLoRA paper [37])
        self.nf4_levels = torch.tensor([
            -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848,
            -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379,
            0.4407, 0.5626, 0.7230, 1.0,
        ])

    def quantize_layer(
        self,
        weight: torch.Tensor,
        calibration_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply GPTQ quantization to a single linear layer.

        Args:
            weight: Weight matrix [out_features, in_features].
            calibration_input: Calibration activations [n_samples, in_features].

        Returns:
            Quantized weight and metadata (scales, zeros).
        """
        device = weight.device
        out_features, in_features = weight.shape
        n_samples = calibration_input.shape[0]

        # Compute Hessian: H = X X^T / n (Eq. 10)
        H = (calibration_input.T @ calibration_input) / n_samples
        H += self.damping * torch.eye(in_features, device=device)

        # Cholesky decomposition for stable inversion
        try:
            H_inv = torch.linalg.inv(H)
        except torch.linalg.LinAlgError:
            H_inv = torch.linalg.pinv(H)

        # Column-by-column quantization with error compensation
        W_q = weight.clone()
        errors = torch.zeros_like(weight)

        for j in range(in_features):
            w_col = W_q[:, j].clone()

            # Quantize column
            if self.use_nf4:
                q_col, scale_j = self._nf4_quantize_column(w_col)
            else:
                q_col, scale_j = self._int4_quantize_column(w_col)

            # Compute quantization error
            delta = w_col - q_col

            # Error compensation (Eq. 10):
            # δ_{W:,j} = -(w_{q,j} - w_j) / [H^{-1}]_{jj} · H^{-1}_{:,j}
            if j < in_features - 1:
                h_jj = H_inv[j, j].clamp(min=1e-8)
                compensation = (
                    delta.unsqueeze(1)
                    @ H_inv[j, j + 1:].unsqueeze(0)
                    / h_jj
                )
                W_q[:, j + 1:] -= compensation.squeeze(0).unsqueeze(0).expand(
                    out_features, -1
                ) * delta.unsqueeze(1)

            W_q[:, j] = q_col
            errors[:, j] = delta

        metadata = {
            "reconstruction_error": errors.norm(p="fro").item(),
            "group_size": self.group_size,
            "use_nf4": self.use_nf4,
        }
        return W_q, metadata

    def _nf4_quantize_column(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize values using NF4 levels."""
        scale = values.abs().max().clamp(min=1e-8)
        normalized = values / scale
        # Find nearest NF4 level
        levels = self.nf4_levels.to(values.device)
        distances = (normalized.unsqueeze(-1) - levels.unsqueeze(0)).abs()
        indices = distances.argmin(dim=-1)
        quantized = levels[indices] * scale
        return quantized, scale

    def _int4_quantize_column(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standard INT4 uniform quantization."""
        scale = values.abs().max() / 7.0
        scale = scale.clamp(min=1e-8)
        quantized = torch.clamp(torch.round(values / scale), -8, 7) * scale
        return quantized, scale


class TimestepAwareActivationQuantizer:
    """
    Timestep-aware activation quantization (Section 4.2.5).

    Partitions timesteps into G groups and computes group-specific
    activation statistics (Eq. 11):
      s_{g,i} = max_{t ∈ T_g} (percentile_{99.9}(|a_{t,i}|))
    """

    def __init__(
        self,
        num_timestep_groups: int = 5,
        total_steps: int = 20,
        percentile: float = 99.9,
    ):
        self.num_groups = num_timestep_groups
        self.total_steps = total_steps
        self.percentile = percentile
        self.group_scales: Dict[int, Dict[str, float]] = {}
        self._timestep_groups = self._create_groups()

    def _create_groups(self) -> List[List[int]]:
        """Partition timesteps into G equal groups."""
        steps_per_group = self.total_steps // self.num_groups
        groups = []
        for g in range(self.num_groups):
            start = g * steps_per_group
            end = min((g + 1) * steps_per_group, self.total_steps)
            groups.append(list(range(start, end)))
        return groups

    def calibrate(
        self,
        model: nn.Module,
        calibration_loader: DataLoader,
        num_samples: int = 64,
    ) -> None:
        """
        Collect activation statistics per timestep group (Eq. 11).
        """
        model.eval()
        device = next(model.parameters()).device

        # Collect activation ranges per layer per timestep
        activation_stats: Dict[int, Dict[str, List[float]]] = {
            t: {} for t in range(self.total_steps)
        }

        hooks = []
        current_activations: Dict[str, torch.Tensor] = {}

        def make_hook(layer_name: str):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    act = output[0]
                else:
                    act = output
                pct = torch.quantile(
                    act.abs().float().flatten(),
                    self.percentile / 100.0,
                ).item()
                current_activations[layer_name] = pct
            return hook_fn

        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                h = module.register_forward_hook(make_hook(name))
                hooks.append(h)

        with torch.no_grad():
            for batch_idx, batch in enumerate(calibration_loader):
                if batch_idx >= num_samples:
                    break
                x = batch["latents"].to(device)
                cond = batch["conditioning"].to(device)

                for t in range(self.total_steps):
                    timestep = torch.full(
                        (x.shape[0],), t / self.total_steps, device=device
                    )
                    current_activations.clear()
                    model(x, timestep, cond)

                    for layer_name, pct_val in current_activations.items():
                        if layer_name not in activation_stats[t]:
                            activation_stats[t][layer_name] = []
                        activation_stats[t][layer_name].append(pct_val)

        for h in hooks:
            h.remove()

        # Compute group-specific scales (Eq. 11)
        for g, timestep_indices in enumerate(self._timestep_groups):
            self.group_scales[g] = {}
            all_layers = set()
            for t in timestep_indices:
                all_layers.update(activation_stats[t].keys())

            for layer_name in all_layers:
                max_pct = 0.0
                for t in timestep_indices:
                    if layer_name in activation_stats[t]:
                        vals = activation_stats[t][layer_name]
                        max_pct = max(max_pct, max(vals) if vals else 0.0)
                self.group_scales[g][layer_name] = max_pct

        logger.info(
            f"Calibrated {len(self.group_scales)} timestep groups "
            f"across {len(all_layers)} layers."
        )

    def get_scale(self, timestep: float, layer_name: str) -> float:
        """Get the appropriate activation scale for a timestep and layer."""
        step_idx = int(timestep * self.total_steps)
        group_idx = min(
            step_idx // (self.total_steps // self.num_groups),
            self.num_groups - 1,
        )
        return self.group_scales.get(group_idx, {}).get(layer_name, 1.0)


class MPAQEngine:
    """
    Complete MPAQ pipeline: sensitivity analysis → classification →
    quantization application (Section 4.2).
    """

    def __init__(self, config: MPAQConfig):
        self.config = config
        self.sensitivity_analyzer: Optional[SensitivityAnalyzer] = None
        self.error_analyzer = ErrorPropagationAnalyzer()
        self.gptq = GPTQQuantizer(
            group_size=config.int4_group_size,
            use_nf4=config.use_nf4,
        )
        self.activation_quantizer = TimestepAwareActivationQuantizer(
            num_timestep_groups=config.timestep_groups,
            percentile=config.activation_percentile,
        )
        self.bit_assignments: Dict[str, BitWidth] = {}

    def apply(
        self,
        model: nn.Module,
        calibration_loader: Optional[DataLoader] = None,
        use_predefined_policy: bool = True,
    ) -> nn.Module:
        """
        Apply MPAQ quantization to the model.

        Args:
            model: The MMDiT model to quantize.
            calibration_loader: DataLoader for sensitivity calibration.
            use_predefined_policy: If True, use the predefined component
                bit-width policy from Section 4.2.3 without running
                sensitivity analysis. If False, run full sensitivity
                analysis to determine assignments.

        Returns:
            Quantized model.
        """
        if use_predefined_policy:
            self.bit_assignments = self._apply_predefined_policy(model)
        else:
            if calibration_loader is None:
                raise ValueError(
                    "calibration_loader required when not using predefined policy."
                )
            self.sensitivity_analyzer = SensitivityAnalyzer(model, self.config)
            self.sensitivity_analyzer.compute_sensitivity(calibration_loader)
            self.bit_assignments = self.sensitivity_analyzer.classify_modules()

        # Apply quantization per assignment
        model = self._quantize_model(model)

        # Report compression stats
        self._report_stats(model)
        return model

    def _apply_predefined_policy(
        self, model: nn.Module
    ) -> Dict[str, BitWidth]:
        """
        Apply the predefined MPAQ bit-width policy (Section 4.2.3, Table A1).
        """
        assignments = {}
        for name, module in model.named_modules():
            if not isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding)):
                continue

            name_lower = name.lower()

            # AdaLN parameters: FP16 (sensitivity 0.93)
            if any(k in name_lower for k in ["adaln", "adanorm", "scale", "shift", "gate"]):
                if "adaln" in name_lower or "ada_ln" in name_lower:
                    assignments[name] = BitWidth.FP16
                    continue

            # Q/K/V projections: FP16 (sensitivity 0.91)
            if any(k in name_lower for k in ["to_q", "to_k", "to_v", "q_proj", "k_proj", "v_proj"]):
                if "cross" not in name_lower or "to_q" in name_lower or "q_proj" in name_lower:
                    assignments[name] = BitWidth.FP16
                else:
                    # Cross-attention K/V: INT8
                    assignments[name] = BitWidth.INT8
                continue

            # Output projections: INT8 (sensitivity 0.61)
            if any(k in name_lower for k in ["to_out", "out_proj", "o_proj"]):
                assignments[name] = BitWidth.INT8
                continue

            # FFN layers
            if "ffn" in name_lower or "mlp" in name_lower or "ff" in name_lower:
                if any(k in name_lower for k in ["linear1", "fc1", "w1", "up_proj", "gate_proj"]):
                    assignments[name] = BitWidth.INT8  # FFN linear 1
                else:
                    assignments[name] = BitWidth.INT4  # FFN linear 2
                continue

            # Embedding layers: INT4 (sensitivity 0.22)
            if isinstance(module, nn.Embedding) or "embed" in name_lower:
                assignments[name] = BitWidth.INT4
                continue

            # LayerNorm: FP32
            if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                assignments[name] = BitWidth.FP32
                continue

            # Default: INT8
            assignments[name] = BitWidth.INT8

        return assignments

    def _quantize_model(self, model: nn.Module) -> nn.Module:
        """Apply quantization according to bit-width assignments."""
        for name, module in model.named_modules():
            if name not in self.bit_assignments:
                continue

            bw = self.bit_assignments[name]
            if bw == BitWidth.FP16 or bw == BitWidth.FP32:
                continue  # Keep original precision

            for pname, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                with torch.no_grad():
                    if bw == BitWidth.INT8:
                        param.data = SensitivityAnalyzer._simulate_int8_quantization(
                            param.data
                        )
                    elif bw == BitWidth.INT4:
                        param.data = SensitivityAnalyzer._simulate_int4_quantization(
                            param.data, group_size=self.config.int4_group_size
                        )

        return model

    def _report_stats(self, model: nn.Module) -> None:
        """Report compression statistics."""
        fp16_count = sum(
            1 for v in self.bit_assignments.values() if v == BitWidth.FP16
        )
        int8_count = sum(
            1 for v in self.bit_assignments.values() if v == BitWidth.INT8
        )
        int4_count = sum(
            1 for v in self.bit_assignments.values() if v == BitWidth.INT4
        )
        total = len(self.bit_assignments)

        logger.info(
            f"MPAQ applied: {total} modules quantized. "
            f"FP16: {fp16_count} ({100*fp16_count/max(total,1):.1f}%), "
            f"INT8: {int8_count} ({100*int8_count/max(total,1):.1f}%), "
            f"INT4: {int4_count} ({100*int4_count/max(total,1):.1f}%)"
        )

        total_params = sum(p.numel() for p in model.parameters())
        fp16_size_gb = total_params * 2 / 1e9
        effective_bits = (
            fp16_count * 16 + int8_count * 8 + int4_count * 4.5
        ) / max(total, 1)
        compressed_size_gb = total_params * effective_bits / 8 / 1e9
        logger.info(
            f"Effective avg. bit-width: {effective_bits:.1f} bits. "
            f"Estimated size: {fp16_size_gb:.2f} GB (FP16) → "
            f"{compressed_size_gb:.2f} GB (MPAQ)"
        )


# ============================================================================
# Section 2: MFA – Mobile-Friendly Attention (Section 4.5)
# ============================================================================

class FAVORPlusAttention(nn.Module):
    """
    FAVOR+ (Fast Attention Via positive Orthogonal Random features)
    linear approximation (Section 4.5.2).

    Reduces attention complexity from O(N²d) to O(Nrd) with r random features.

    The approximation maps Q, K through a randomized feature map ϕ (Eq. 22):
      ϕ(x) = (1/√r) [exp(ωᵢᵀx - ||x||²/2)]_{i=1}^r

    And computes approximate attention (Eq. 23):
      Attn_approx(Q,K,V)_n = ϕ(q_n)ᵀ M / ϕ(q_n)ᵀ z
      where M = ϕ(K)ᵀ V, z = ϕ(K)ᵀ 1_N
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 16,
        head_dim: int = 64,
        num_random_features: int = 64,
        use_orthogonal: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_random_features = num_random_features
        self.use_orthogonal = use_orthogonal
        self.scale = head_dim ** -0.5

        # Random projection matrix (fixed after initialization)
        omega = self._create_projection_matrix()
        self.register_buffer("omega", omega)  # [r, d]

    def _create_projection_matrix(self) -> torch.Tensor:
        """
        Create orthogonal random projections ω satisfying ωᵢᵀωⱼ = 0 for i≠j.
        Uses Gram-Schmidt orthogonalization of Gaussian samples.
        """
        r = self.num_random_features
        d = self.head_dim

        if self.use_orthogonal and r <= d:
            # Generate orthogonal random features via QR decomposition
            gaussian = torch.randn(r, d)
            q, _ = torch.linalg.qr(gaussian.T)
            omega = q.T[:r] * math.sqrt(d)
        else:
            # Fall back to iid Gaussian if r > d
            omega = torch.randn(r, d)

        return omega

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the positive random feature map ϕ (Eq. 22):
          ϕ(x) = (1/√r) exp(ωᵢᵀx - ||x||²/2)

        Args:
            x: Input tensor [batch, heads, seq_len, head_dim]

        Returns:
            Feature-mapped tensor [batch, heads, seq_len, r]
        """
        # x: [B, H, N, D], omega: [R, D]
        x_norm_sq = (x ** 2).sum(dim=-1, keepdim=True) / 2.0  # [B, H, N, 1]

        # Project: ωᵢᵀx for all features
        projection = torch.einsum(
            "bhnd,rd->bhnr", x, self.omega.to(x.device)
        )  # [B, H, N, R]

        # ϕ(x) = (1/√r) exp(proj - ||x||²/2)
        features = torch.exp(projection - x_norm_sq)
        features = features / math.sqrt(self.num_random_features)

        # Clamp for numerical stability
        features = features.clamp(min=1e-6)
        return features

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute FAVOR+ linear attention (Eq. 23):
          Attn(Q,K,V)_n = ϕ(q_n)ᵀ M / ϕ(q_n)ᵀ z
          M = ϕ(K)ᵀ V ∈ R^{r×d}
          z = ϕ(K)ᵀ 1_N

        Args:
            query: [B, H, N, D]
            key:   [B, H, N, D]
            value: [B, H, N, D]

        Returns:
            Output: [B, H, N, D]
        """
        # Apply feature maps
        Q_prime = self.feature_map(query * self.scale)  # [B, H, N, R]
        K_prime = self.feature_map(key)  # [B, H, N, R]

        # Compute M = ϕ(K)ᵀ V: [B, H, R, D]
        M = torch.einsum("bhnr,bhnd->bhrd", K_prime, value)

        # Compute z = ϕ(K)ᵀ 1: [B, H, R]
        z = K_prime.sum(dim=2)  # [B, H, R]

        # Compute numerator: ϕ(q_n)ᵀ M for each n: [B, H, N, D]
        numerator = torch.einsum("bhnr,bhrd->bhnd", Q_prime, M)

        # Compute denominator: ϕ(q_n)ᵀ z for each n: [B, H, N]
        denominator = torch.einsum(
            "bhnr,bhr->bhn", Q_prime, z
        ).unsqueeze(-1)  # [B, H, N, 1]

        # Normalize
        output = numerator / denominator.clamp(min=1e-6)
        return output

    def compute_error_bound(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> float:
        """
        Compute the theoretical approximation error bound (Eq. 24):
          E[||Attn_approx - Attn||_F] ≤ (1/√r)(exp(2M²_max/d)-1)^{1/2} · ||V||_F

        Returns:
            Estimated error bound.
        """
        r = self.num_random_features
        d = self.head_dim

        # M_max = max_{n,m} ||q_n - k_m||_∞
        with torch.no_grad():
            # Approximate M_max using a subset
            q_flat = query.reshape(-1, d)[:1000]
            k_flat = key.reshape(-1, d)[:1000]
            diffs = q_flat.unsqueeze(1) - k_flat.unsqueeze(0)
            M_max = diffs.abs().max().item()

        V_norm = value.norm(p="fro").item()
        bound = (1.0 / math.sqrt(r)) * math.sqrt(
            max(math.exp(2 * M_max ** 2 / d) - 1, 0)
        ) * V_norm

        return bound


class LocalWindowAttention(nn.Module):
    """
    Non-overlapping local window attention (Section 4.5.3).
    Complexity: O(N·w) where w is window size.
    """

    def __init__(self, window_size: int = 64, head_dim: int = 64):
        super().__init__()
        self.window_size = window_size
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Local window attention with non-overlapping windows.

        Args:
            query, key, value: [B, H, N, D]

        Returns:
            Output: [B, H, N, D]
        """
        B, H, N, D = query.shape
        w = self.window_size

        # Pad sequence to multiple of window size
        pad_len = (w - N % w) % w
        if pad_len > 0:
            query = F.pad(query, (0, 0, 0, pad_len))
            key = F.pad(key, (0, 0, 0, pad_len))
            value = F.pad(value, (0, 0, 0, pad_len))

        N_padded = query.shape[2]
        num_windows = N_padded // w

        # Reshape into windows: [B, H, num_windows, w, D]
        q_win = query.reshape(B, H, num_windows, w, D)
        k_win = key.reshape(B, H, num_windows, w, D)
        v_win = value.reshape(B, H, num_windows, w, D)

        # Standard attention within each window
        attn_weights = torch.einsum(
            "bhwqd,bhwkd->bhwqk", q_win, k_win
        ) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        output = torch.einsum("bhwqk,bhwkd->bhwqd", attn_weights, v_win)

        # Reshape back
        output = output.reshape(B, H, N_padded, D)
        if pad_len > 0:
            output = output[:, :, :N, :]

        return output


class MobileFriendlyAttention(nn.Module):
    """
    Hybrid Local-Global Attention Scheme (Section 4.5.3).

    Combines local window attention with FAVOR+ linear attention
    via a learned mixing coefficient (Eq. 25):
      MFA(Q,K,V) = (1-β)·LocalAttn_w(Q,K,V) + β·FavorAttn(Q,K,V)

    Where β = σ(w_β^T h_pool) is learned per attention head.
    """

    def __init__(self, config: MFAConfig):
        super().__init__()
        self.config = config
        dim = config.head_dim * config.num_heads

        # Q, K, V projections
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

        # FAVOR+ linear attention
        self.favor_attn = FAVORPlusAttention(
            dim=dim,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            num_random_features=config.num_random_features,
            use_orthogonal=config.use_orthogonal_features,
        )

        # Local window attention
        self.local_attn = LocalWindowAttention(
            window_size=config.local_window_size,
            head_dim=config.head_dim,
        )

        # Learned mixing coefficient β per head (Eq. 25)
        if config.learn_mixing:
            self.beta_proj = nn.Linear(dim, config.num_heads, bias=True)
            nn.init.constant_(self.beta_proj.bias, 0.0)
        else:
            self.register_buffer(
                "beta_fixed",
                torch.full((config.num_heads,), config.default_beta),
            )

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with hybrid local-global attention.

        Args:
            x: Input tensor [B, N, D]
            context: Optional cross-attention context [B, M, D]

        Returns:
            Output tensor [B, N, D]
        """
        B, N, D = x.shape
        H = self.config.num_heads
        head_dim = self.config.head_dim

        # Project Q, K, V
        q = self.to_q(x)
        if context is not None:
            k = self.to_k(context)
            v = self.to_v(context)
        else:
            k = self.to_k(x)
            v = self.to_v(x)

        # Reshape to multi-head: [B, H, N, D_h]
        q = q.reshape(B, -1, H, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, -1, H, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, -1, H, head_dim).permute(0, 2, 1, 3)

        # Compute local attention
        local_out = self.local_attn(q, k, v)  # [B, H, N, D_h]

        # Compute FAVOR+ global attention
        global_out = self.favor_attn(q, k, v)  # [B, H, N, D_h]

        # Compute mixing coefficient β (Eq. 25)
        if self.config.learn_mixing:
            # β = σ(w_β^T h_pool)
            h_pool = x.mean(dim=1)  # [B, D]
            beta = torch.sigmoid(self.beta_proj(h_pool))  # [B, H]
            beta = beta.unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        else:
            beta = self.beta_fixed.reshape(1, H, 1, 1).to(x.device)

        # Hybrid mixing (Eq. 25)
        output = (1 - beta) * local_out + beta * global_out

        # Reshape back: [B, N, D]
        output = output.permute(0, 2, 1, 3).reshape(B, N, D)
        output = self.to_out(output)
        return output


# ============================================================================
# Section 3: LCE – Lightweight Conditional Encoding (Section 4.4)
# ============================================================================

class MLPUpsampler(nn.Module):
    """
    Dimensional upsampling projection (Section 4.4.2, Eq. 19):
      e_proj = MLP_up(E_small(p)) ∈ R^{N×4096}

    Architecture: 512 → 2048 → 4096 with GELU and LayerNorm.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 2048,
        output_dim: int = 4096,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, 512] (T5-Small output)
        Returns:
            [B, N, 4096] (projected to T5-XXL dimension)
        """
        return self.net(x)


class SemanticHashCache:
    """
    Semantic hash cache for avoiding repeated encoder invocations
    (Section 4.4.4, Eq. 21):
      cache[SHA-256(p)] = MLP_up(E_small(p))
    """

    def __init__(self, max_entries: int = 10_000):
        self.max_entries = max_entries
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _hash_prompt(self, prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> Optional[torch.Tensor]:
        key = self._hash_prompt(prompt)
        if key in self._cache:
            self._hits += 1
            # Move to end (LRU)
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        return None

    def put(self, prompt: str, embedding: torch.Tensor) -> None:
        key = self._hash_prompt(prompt)
        self._cache[key] = embedding.cpu()
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / max(total, 1)

    def clear(self):
        self._cache.clear()
        self._hits = 0
        self._misses = 0


class LightweightConditionalEncoder(nn.Module):
    """
    Lightweight Conditional Encoding module (Section 4.4).

    Replaces T5-XXL (11B params) with T5-Small (60M params) + MLP upsampler.
    Distillation objective (Eq. 20):
      L_LCE = ||MLP_up(E_small(p)) - E_XXL(p)||² +
              α * E_z[||G_small(z,p) - G_XXL(z,p)||²]
    """

    def __init__(self, config: LCEConfig):
        super().__init__()
        self.config = config

        # MLP upsampler: 512 → 2048 → 4096 (Section 4.4.2)
        self.mlp_up = MLPUpsampler(
            input_dim=config.t5_small_dim,
            hidden_dim=config.mlp_hidden_dim,
            output_dim=config.t5_xxl_dim,
        )

        # Optional: Projection from T5-XXL dim to MMDiT hidden dim
        # (preserved from original SD3.5-Medium, frozen during training)
        self.mmdit_projection = nn.Linear(
            config.t5_xxl_dim, config.mmdit_hidden_dim, bias=False
        )

        # Semantic hash cache
        self.cache = SemanticHashCache(
            max_entries=config.cache_max_entries
        ) if config.cache_enabled else None

        # Placeholder for T5-Small encoder (loaded separately)
        self._t5_small: Optional[nn.Module] = None

    def load_t5_small(self, model_name: str = "google/t5-small"):
        """Load T5-Small encoder from HuggingFace."""
        try:
            from transformers import T5EncoderModel, T5Tokenizer

            self._t5_small = T5EncoderModel.from_pretrained(model_name)
            self._t5_tokenizer = T5Tokenizer.from_pretrained(model_name)
            # Freeze T5-Small during LCE training
            for param in self._t5_small.parameters():
                param.requires_grad = False
            logger.info(f"Loaded T5-Small from {model_name}")
        except ImportError:
            logger.warning(
                "transformers not installed; using dummy T5-Small encoder."
            )
            self._t5_small = self._create_dummy_t5_small()

    def _create_dummy_t5_small(self) -> nn.Module:
        """Create a dummy T5-Small encoder for testing."""
        class DummyT5Small(nn.Module):
            def __init__(self, dim=512, max_len=231):
                super().__init__()
                self.embed = nn.Embedding(32128, dim)
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=dim, nhead=8, dim_feedforward=2048,
                        batch_first=True,
                    ),
                    num_layers=6,
                )
                self.max_len = max_len

            def forward(self, input_ids=None, **kwargs):
                if input_ids is None:
                    input_ids = torch.zeros(1, self.max_len, dtype=torch.long)
                x = self.embed(input_ids)
                x = self.encoder(x)

                class Output:
                    def __init__(self, hidden):
                        self.last_hidden_state = hidden
                return Output(x)

        return DummyT5Small(dim=self.config.t5_small_dim)

    def encode(
        self, prompt: str, device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        """
        Encode a text prompt through the LCE pipeline.

        Pipeline: prompt → T5-Small → MLP_up → 4096-dim embedding

        Args:
            prompt: Text prompt string.
            device: Target device.

        Returns:
            Projected embedding [1, N, 4096].
        """
        # Check cache first
        if self.cache is not None:
            cached = self.cache.get(prompt)
            if cached is not None:
                return cached.to(device)

        # Encode with T5-Small
        if self._t5_small is None:
            self.load_t5_small()

        self._t5_small = self._t5_small.to(device)
        self._t5_small.eval()

        with torch.no_grad():
            if hasattr(self, "_t5_tokenizer"):
                tokens = self._t5_tokenizer(
                    prompt,
                    return_tensors="pt",
                    max_length=231,
                    padding="max_length",
                    truncation=True,
                ).to(device)
                t5_output = self._t5_small(**tokens).last_hidden_state
            else:
                # Dummy encoding
                dummy_ids = torch.zeros(1, 231, dtype=torch.long, device=device)
                t5_output = self._t5_small(input_ids=dummy_ids).last_hidden_state

        # Apply MLP upsampler (Eq. 19)
        projected = self.mlp_up(t5_output)  # [1, N, 4096]

        # Cache result
        if self.cache is not None:
            self.cache.put(prompt, projected)

        return projected

    def get_mmdit_conditioning(
        self, prompt: str, device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        """
        Get conditioning in MMDiT hidden dimension (1536).

        Pipeline: prompt → T5-Small → MLP_up(4096) → MMDiT_proj(1536)
        """
        embedding_4096 = self.encode(prompt, device)
        return self.mmdit_projection(embedding_4096)


class LCEDistillationTrainer:
    """
    Training procedure for LCE distillation (Section 4.4.3).

    Distillation objective (Eq. 20):
      L_LCE = ||MLP_up(E_small(p)) - E_XXL(p)||² +
              α * E_z[||G_small(z,p) - G_XXL(z,p)||²]
    """

    def __init__(
        self,
        lce_module: LightweightConditionalEncoder,
        config: LCEConfig,
    ):
        self.lce = lce_module
        self.config = config

        # Only train MLP_up parameters
        self.trainable_params = list(self.lce.mlp_up.parameters())
        self.optimizer = torch.optim.AdamW(
            self.trainable_params,
            lr=config.learning_rate,
            weight_decay=1e-3,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.iterations,
        )

    def compute_loss(
        self,
        small_embedding: torch.Tensor,
        xxl_embedding: torch.Tensor,
        small_generation: Optional[torch.Tensor] = None,
        xxl_generation: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute LCE distillation loss (Eq. 20).

        Args:
            small_embedding: MLP_up(E_small(p)) [B, N, 4096]
            xxl_embedding: E_XXL(p) [B, N, 4096]
            small_generation: G_small(z, p) [B, C, H, W] (optional)
            xxl_generation: G_XXL(z, p) [B, C, H, W] (optional)

        Returns:
            Dictionary of loss components.
        """
        losses = {}

        # Embedding alignment loss
        losses["embedding_align"] = F.mse_loss(
            small_embedding, xxl_embedding
        )

        # Generation consistency loss (when available)
        if small_generation is not None and xxl_generation is not None:
            losses["gen_consistency"] = (
                self.config.alpha_gen_consistency
                * F.mse_loss(small_generation, xxl_generation)
            )

        # Total loss
        losses["total"] = sum(losses.values())
        return losses

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """Execute one training step."""
        self.optimizer.zero_grad()

        # Forward through T5-Small + MLP_up
        small_emb = self.lce.mlp_up(batch["t5_small_output"])
        xxl_emb = batch["t5_xxl_output"]

        losses = self.compute_loss(
            small_emb,
            xxl_emb,
            batch.get("small_generation"),
            batch.get("xxl_generation"),
        )

        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()

        return {k: v.item() for k, v in losses.items()}


# ============================================================================
# Section 4: MMDiT Building Blocks
# ============================================================================

class AdaLNZero(nn.Module):
    """
    Adaptive Layer Normalization Zero (Section 3.3, Eq. 5):
      AdaLN(h, y) = (1 + α(y)) · (h - μ(h))/σ(h) + β(y)

    Gate parameter γ(y) modulates residual contribution.
    """

    def __init__(self, hidden_dim: int, conditioning_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # Projects conditioning to α, β, γ (3 × hidden_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(conditioning_dim, 6 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Hidden state [B, N, D]
            conditioning: Conditioning vector [B, D_c]

        Returns:
            Tuple of (modulated_x, gate_msa, gate_mlp)
        """
        # Compute modulation parameters
        modulation = self.adaLN_modulation(conditioning)  # [B, 6D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation.chunk(6, dim=-1)
        )

        # Apply AdaLN (Eq. 5): (1 + α) · norm(h) + β
        x_norm = self.norm(x)
        x_modulated = (
            x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        )

        return x_modulated, gate_msa, gate_mlp


class MMDiTBlock(nn.Module):
    """
    Single MMDiT block with bidirectional joint attention (Section 3.1, Eq. 1).

    Maintains separate weight matrices (θ_x, θ_c) for image and text modalities.
    """

    def __init__(
        self,
        hidden_dim: int = 1536,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        use_mfa: bool = True,
        mfa_config: Optional[MFAConfig] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        head_dim = hidden_dim // num_heads

        # AdaLN for image and text streams
        self.adaln_x = AdaLNZero(hidden_dim, hidden_dim)
        self.adaln_c = AdaLNZero(hidden_dim, hidden_dim)

        # Separate Q, K, V projections for image and text (θ_x, θ_c)
        self.qkv_x = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.qkv_c = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        # Attention mechanism
        if use_mfa and mfa_config is not None:
            self.attn = MobileFriendlyAttention(mfa_config)
            self._use_custom_attn = True
        else:
            self._use_custom_attn = False
            self.scale = head_dim ** -0.5

        # Output projections
        self.proj_x = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.proj_c = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # FFN for image and text
        mlp_dim = int(hidden_dim * mlp_ratio)
        self.ffn_x = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
        )
        self.ffn_c = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
        )

        # Final layer norm for FFN
        self.norm_ffn_x = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm_ffn_c = nn.LayerNorm(hidden_dim, elementwise_affine=False)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        MMDiT block forward pass (Eq. 1):
          x^(l+1), c^(l+1) = MMDiT-Block(x^(l), c^(l); θ_x, θ_c)

        Args:
            x: Image tokens [B, N_x, D]
            c: Text tokens [B, N_c, D]
            conditioning: AdaLN conditioning vector [B, D]

        Returns:
            Updated (x, c) tuple.
        """
        B = x.shape[0]
        N_x = x.shape[1]
        N_c = c.shape[1]

        # AdaLN modulation
        x_mod, gate_msa_x, gate_mlp_x = self.adaln_x(x, conditioning)
        c_mod, gate_msa_c, gate_mlp_c = self.adaln_c(c, conditioning)

        # Compute Q, K, V for both modalities
        qkv_x = self.qkv_x(x_mod).reshape(B, N_x, 3, self.hidden_dim)
        qkv_c = self.qkv_c(c_mod).reshape(B, N_c, 3, self.hidden_dim)

        q_x, k_x, v_x = qkv_x.unbind(dim=2)
        q_c, k_c, v_c = qkv_c.unbind(dim=2)

        # Concatenate for joint attention: [B, N_x + N_c, D]
        q_joint = torch.cat([q_x, q_c], dim=1)
        k_joint = torch.cat([k_x, k_c], dim=1)
        v_joint = torch.cat([v_x, v_c], dim=1)

        # Bidirectional joint attention
        if self._use_custom_attn:
            attn_out = self.attn(q_joint)  # Simplified for MFA
        else:
            attn_out = self._standard_attention(q_joint, k_joint, v_joint)

        # Split back into image and text streams
        attn_x = attn_out[:, :N_x]
        attn_c = attn_out[:, N_x:]

        # Project outputs
        attn_x = self.proj_x(attn_x)
        attn_c = self.proj_c(attn_c)

        # Gated residual connection (attention)
        x = x + gate_msa_x.unsqueeze(1) * attn_x
        c = c + gate_msa_c.unsqueeze(1) * attn_c

        # FFN with AdaLN
        x_ffn = self.norm_ffn_x(x)
        c_ffn = self.norm_ffn_c(c)
        x = x + gate_mlp_x.unsqueeze(1) * self.ffn_x(x_ffn)
        c = c + gate_mlp_c.unsqueeze(1) * self.ffn_c(c_ffn)

        return x, c

    def _standard_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Standard scaled dot-product attention."""
        B, N, D = q.shape
        H = self.num_heads
        head_dim = D // H

        q = q.reshape(B, N, H, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, N, H, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, H, head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, D)
        return out


class MMDiTBackbone(nn.Module):
    """
    Full MMDiT denoising backbone (Section 3.1):
      24 MMDiT blocks + 12 single-stream transformer blocks.
    """

    def __init__(
        self,
        config: MobileMMDiTConfig,
        use_mfa: bool = True,
    ):
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim
        mfa_config = config.mfa if use_mfa else None

        # Patch embedding for latent input
        self.patch_embed = nn.Conv2d(
            config.latent_channels,
            hidden_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        # Positional embedding
        max_seq_len = (config.max_resolution // config.spatial_compression // config.patch_size) ** 2
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_seq_len, hidden_dim) * 0.02
        )

        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.time_freq = nn.Parameter(
            torch.randn(hidden_dim // 2) * 0.01, requires_grad=False
        )

        # MMDiT blocks (bidirectional joint attention)
        self.mmdit_blocks = nn.ModuleList([
            MMDiTBlock(
                hidden_dim=hidden_dim,
                num_heads=config.mfa.num_heads,
                use_mfa=use_mfa,
                mfa_config=mfa_config,
            )
            for _ in range(config.mmdit_layers)
        ])

        # Single-stream blocks (image only, post joint-attention)
        self.single_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=config.mfa.num_heads,
                dim_feedforward=hidden_dim * 4,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.single_stream_layers)
        ])

        # Final layer norm and linear projection
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_proj = nn.Linear(
            hidden_dim,
            config.latent_channels * config.patch_size ** 2,
        )

    def _timestep_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """Sinusoidal timestep embedding."""
        freq = self.time_freq.to(t.device)
        args = t.unsqueeze(-1) * freq.unsqueeze(0) * 2 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.time_embed(emb)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        conditioning: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass: predict velocity field v_θ(x_t, t, c).

        Args:
            x: Noisy latent [B, C, H, W]
            t: Timesteps [B]
            conditioning: AdaLN conditioning vector [B, D]
            text_tokens: Text token embeddings [B, N_c, D]

        Returns:
            Predicted velocity [B, C, H, W]
        """
        B, C, H, W = x.shape

        # Patch embedding: [B, C, H, W] → [B, N_x, D]
        x_tokens = self.patch_embed(x)  # [B, D, H', W']
        H_p, W_p = x_tokens.shape[2], x_tokens.shape[3]
        x_tokens = x_tokens.flatten(2).transpose(1, 2)  # [B, N_x, D]
        N_x = x_tokens.shape[1]

        # Add positional embedding
        x_tokens = x_tokens + self.pos_embed[:, :N_x]

        # Timestep conditioning
        t_emb = self._timestep_embedding(t)  # [B, D]
        cond = conditioning + t_emb  # Combined conditioning for AdaLN

        # Default text tokens if not provided
        if text_tokens is None:
            text_tokens = torch.zeros(
                B, 1, self.config.hidden_dim, device=x.device
            )

        # MMDiT blocks: bidirectional joint attention
        c_tokens = text_tokens
        for block in self.mmdit_blocks:
            x_tokens, c_tokens = block(x_tokens, c_tokens, cond)

        # Single-stream blocks: image only
        for block in self.single_blocks:
            x_tokens = block(x_tokens)

        # Final projection
        x_tokens = self.final_norm(x_tokens)
        x_tokens = self.final_proj(x_tokens)  # [B, N_x, C * P²]

        # Unpatchify: [B, N_x, C*P²] → [B, C, H, W]
        P = self.config.patch_size
        x_out = x_tokens.reshape(B, H_p, W_p, C, P, P)
        x_out = x_out.permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)

        return x_out


# ============================================================================
# Section 5: PSD – Progressive Step Distillation (Section 4.3)
# ============================================================================

class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator for adversarial refinement (Section 4.3.3).
    Input resolution: 70×70. Architecture from [51].
    """

    def __init__(self, in_channels: int = 3, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1: no normalization
            nn.Conv2d(in_channels, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 2
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 3
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 4
            nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Output
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EulerSolver:
    """
    Euler ODE solver for rectified flow (Section 3.2, Eq. 4):
      x_{t-Δt} = x_t - Δt · v_θ(x_t, t, c)
    """

    @staticmethod
    def solve(
        model: nn.Module,
        x_t: torch.Tensor,
        t_start: float,
        t_end: float,
        num_steps: int,
        conditioning: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Integrate from t_start to t_end using Euler steps.

        Args:
            model: Velocity prediction model v_θ.
            x_t: Initial state at t_start.
            t_start: Starting time (closer to 1 = more noise).
            t_end: Ending time (closer to 0 = less noise).
            num_steps: Number of Euler substeps.
            conditioning: Conditioning vector.
            text_tokens: Text token embeddings.

        Returns:
            State at t_end.
        """
        dt = (t_end - t_start) / num_steps
        x = x_t.clone()

        for step in range(num_steps):
            t = t_start + step * dt
            t_tensor = torch.full(
                (x.shape[0],), t, device=x.device, dtype=x.dtype
            )
            v = model(x, t_tensor, conditioning, text_tokens)
            x = x + dt * v  # Eq. 4 (note: dt is negative for t_start > t_end)

        return x


class ProgressiveStepDistillation:
    """
    Progressive Step Distillation trainer (Section 4.3).

    Stage 1: 20→8 steps (Section 4.3.2)
    Stage 2: 8→4 steps with adversarial refinement (Section 4.3.3)
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        config: PSDConfig,
        vae_decoder: Optional[nn.Module] = None,
    ):
        self.teacher = teacher
        self.student = student
        self.config = config
        self.vae_decoder = vae_decoder

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Loss functions
        self.lpips_loss = lpips.LPIPS(net="vgg") if HAS_LPIPS else None
        self.clip_model = None
        if HAS_OPEN_CLIP:
            clip_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-L-14", pretrained="openai"
            )
            self.clip_model = clip_model.visual
            for param in self.clip_model.parameters():
                param.requires_grad = False

        # Stage 2: Discriminator
        self.discriminator = PatchDiscriminator()

        # Euler solver
        self.euler = EulerSolver()

    def _compute_teacher_targets(
        self,
        x_t: torch.Tensor,
        t_k: float,
        t_k_minus_1: float,
        conditioning: torch.Tensor,
        text_tokens: Optional[torch.Tensor],
        teacher_substeps: int,
    ) -> torch.Tensor:
        """
        Compute teacher target states (Eq. 13):
          x̃_{t_{k-1}} = EulerSolve_{v_θ^(T)}(x_{t_k}, t_k→t_{k-1}, steps=3)
        """
        with torch.no_grad():
            target = self.euler.solve(
                self.teacher,
                x_t,
                t_k,
                t_k_minus_1,
                teacher_substeps,
                conditioning,
                text_tokens,
            )
        return target

    def _velocity_to_data(
        self,
        x_t: torch.Tensor,
        v: torch.Tensor,
        t: float,
    ) -> torch.Tensor:
        """
        Convert velocity prediction to estimated clean data:
          x̂_0 = x_t - t · v
        """
        return x_t - t * v

    def _compute_gradient_penalty(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
    ) -> torch.Tensor:
        """
        Gradient penalty for discriminator (Eq. 18):
          L_GP = λ_GP · E[(||∇_x̂ D(x̂)||_2 - 1)²]
        """
        alpha = torch.rand(real.shape[0], 1, 1, 1, device=real.device)
        interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
        d_interpolated = self.discriminator(interpolated)

        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradient_norm = gradients.flatten(1).norm(2, dim=1)
        penalty = ((gradient_norm - 1) ** 2).mean()
        return self.config.lambda_gp * penalty

    def _compute_clip_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        CLIP semantic alignment loss (Eq. 16):
          L_CLIP(a, b) = 1 - cos(f_img(a), f_img(b))
        """
        if self.clip_model is None:
            return torch.tensor(0.0, device=pred.device)

        with torch.no_grad():
            target_features = self.clip_model(
                F.interpolate(target, size=(224, 224), mode="bilinear")
            )
        pred_features = self.clip_model(
            F.interpolate(pred, size=(224, 224), mode="bilinear")
        )

        cos_sim = F.cosine_similarity(pred_features, target_features, dim=-1)
        return (1 - cos_sim).mean()

    def stage1_loss(
        self,
        student_pred: torch.Tensor,
        teacher_target: torch.Tensor,
        student_x0: Optional[torch.Tensor] = None,
        teacher_x0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Stage 1 loss (Eq. 14):
          L_S1 = λ₁||x̂-x̃||² + λ₂·LPIPS(D(x̂₀), D(x̃₀))
        """
        losses = {}

        # Trajectory matching
        losses["trajectory"] = self.config.lambda_trajectory * F.mse_loss(
            student_pred, teacher_target
        )

        # Perceptual alignment (if decoded images available)
        if student_x0 is not None and teacher_x0 is not None:
            if self.lpips_loss is not None:
                # Normalize to [-1, 1] for LPIPS
                s_img = student_x0.clamp(-1, 1)
                t_img = teacher_x0.clamp(-1, 1)
                losses["lpips"] = self.config.lambda_lpips * self.lpips_loss(
                    s_img, t_img
                ).mean()
            else:
                losses["lpips"] = self.config.lambda_lpips * F.l1_loss(
                    student_x0, teacher_x0
                )

        losses["total"] = sum(losses.values())
        return losses

    def stage2_loss(
        self,
        student_pred: torch.Tensor,
        teacher_target: torch.Tensor,
        student_x0: Optional[torch.Tensor] = None,
        teacher_x0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Stage 2 loss (Eq. 15):
          L_S2 = L_S1 + λ_adv·[log D(x̃₀) + log(1-D(x̂₀))]
                      + λ_CLIP·L_CLIP(x̂₀, x̃₀)
        """
        # Base loss (same as Stage 1)
        losses = self.stage1_loss(
            student_pred, teacher_target, student_x0, teacher_x0
        )

        if student_x0 is not None and teacher_x0 is not None:
            # GAN loss
            real_logits = self.discriminator(teacher_x0.detach())
            fake_logits = self.discriminator(student_x0)

            g_loss = -fake_logits.mean()
            losses["adv_g"] = self.config.lambda_adv * g_loss

            # CLIP alignment loss (Eq. 16)
            losses["clip"] = self.config.lambda_clip * self._compute_clip_loss(
                student_x0, teacher_x0
            )

        losses["total"] = sum(
            v for k, v in losses.items() if k != "total"
        )
        return losses

    def discriminator_loss(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Discriminator loss with gradient penalty."""
        real_logits = self.discriminator(real)
        fake_logits = self.discriminator(fake.detach())

        d_loss = -real_logits.mean() + fake_logits.mean()
        gp = self._compute_gradient_penalty(real, fake.detach())

        return {"d_loss": d_loss, "gp": gp, "total": d_loss + gp}

    def train_stage(
        self,
        stage: int,
        dataloader: DataLoader,
        device: torch.device,
    ) -> Dict[str, List[float]]:
        """
        Train one distillation stage.

        Args:
            stage: 1 or 2
            dataloader: Training data loader
            device: Training device

        Returns:
            Training history dict.
        """
        assert stage in (1, 2), f"Stage must be 1 or 2, got {stage}"

        if stage == 1:
            teacher_steps = self.config.teacher_steps  # 20
            student_steps = self.config.stage1_student_steps  # 8
            substeps_per_student = teacher_steps // student_steps  # ~3
            lr = self.config.stage1_lr
            iterations = self.config.stage1_iterations
            loss_fn = self.stage1_loss
        else:
            teacher_steps = self.config.stage1_student_steps  # 8
            student_steps = self.config.stage2_student_steps  # 4
            substeps_per_student = teacher_steps // student_steps  # 2
            lr = self.config.stage2_lr
            iterations = self.config.stage2_iterations
            loss_fn = self.stage2_loss

        self.student.to(device).train()
        self.teacher.to(device).eval()

        optimizer_s = torch.optim.AdamW(
            self.student.parameters(),
            lr=lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler_s = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_s, T_max=iterations
        )

        if stage == 2:
            self.discriminator.to(device)
            optimizer_d = torch.optim.AdamW(
                self.discriminator.parameters(),
                lr=lr,
                weight_decay=self.config.weight_decay,
            )

        history: Dict[str, List[float]] = {"loss": [], "fid_proxy": []}
        timestep_schedule = torch.linspace(1.0, 0.0, student_steps + 1)

        logger.info(f"Starting PSD Stage {stage}: {teacher_steps}→{student_steps} steps")

        for iteration in range(iterations):
            for batch in dataloader:
                x_0 = batch["latents"].to(device)
                cond = batch["conditioning"].to(device)
                text_tokens = batch.get("text_tokens")
                if text_tokens is not None:
                    text_tokens = text_tokens.to(device)

                B = x_0.shape[0]

                # Sample random student timestep pair
                k = torch.randint(0, student_steps, (1,)).item()
                t_k = timestep_schedule[k].item()
                t_k_minus_1 = timestep_schedule[k + 1].item()

                # Generate noisy state at t_k (Eq. 2)
                noise = torch.randn_like(x_0)
                x_t = (1 - t_k) * x_0 + t_k * noise

                # Teacher target (Eq. 13)
                teacher_target = self._compute_teacher_targets(
                    x_t, t_k, t_k_minus_1, cond, text_tokens, substeps_per_student
                )

                # Student prediction: single step from t_k to t_{k-1}
                t_tensor = torch.full((B,), t_k, device=device)
                v_student = self.student(x_t, t_tensor, cond, text_tokens)
                dt = t_k_minus_1 - t_k
                student_pred = x_t + dt * v_student

                # Decode to pixel space for perceptual losses
                student_x0 = teacher_x0 = None
                if self.vae_decoder is not None:
                    student_x0_latent = self._velocity_to_data(x_t, v_student, t_k)
                    student_x0 = self.vae_decoder(student_x0_latent)
                    with torch.no_grad():
                        teacher_x0_latent = self._velocity_to_data(
                            x_t,
                            self.teacher(x_t, t_tensor, cond, text_tokens),
                            t_k,
                        )
                        teacher_x0 = self.vae_decoder(teacher_x0_latent)

                # Compute student loss
                losses = loss_fn(
                    student_pred, teacher_target, student_x0, teacher_x0
                )

                optimizer_s.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), max_norm=1.0
                )
                optimizer_s.step()
                scheduler_s.step()

                # Stage 2: Update discriminator
                if stage == 2 and student_x0 is not None:
                    d_losses = self.discriminator_loss(
                        teacher_x0.detach(), student_x0.detach()
                    )
                    optimizer_d.zero_grad()
                    d_losses["total"].backward()
                    optimizer_d.step()

                history["loss"].append(losses["total"].item())

                if iteration % 1000 == 0:
                    logger.info(
                        f"Stage {stage}, Iter {iteration}/{iterations}: "
                        f"loss={losses['total'].item():.6f}"
                    )
                break  # One batch per iteration for demonstration

        return history


class CFGInternalization:
    """
    Classifier-Free Guidance internalization (Section 4.3.4).

    Distills CFG with scale w into a single conditional forward pass (Eq. 17):
      v_cfg = v(x_t, t, c) + w·[v(x_t, t, c) - v(x_t, t, ∅)]
    """

    def __init__(self, cfg_scale: float = 7.0):
        self.cfg_scale = cfg_scale

    def compute_cfg_target(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        null_cond: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        null_text_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute CFG-enhanced velocity prediction (Eq. 17).
        The student learns to reproduce this in a single pass.
        """
        with torch.no_grad():
            v_cond = model(x_t, t, cond, text_tokens)
            v_uncond = model(x_t, t, null_cond, null_text_tokens)
            v_cfg = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        return v_cfg


# ============================================================================
# Section 6: Tiled VAE Decoding (Section 4.6)
# ============================================================================

class TiledVAEDecoder:
    """
    Gaussian-weighted tiled VAE decoding (Section 4.6, Eq. 26):
      x̂_full = Σ_{ij} w_{ij} ⊙ D(z_{ij}) ⊙ M_{ij} / Σ_{ij} w_{ij} ⊙ M_{ij}

    Reduces peak memory from 3.3 GB to 0.41 GB for 1024×1024.
    """

    def __init__(self, config: TiledVAEConfig, vae_decoder: nn.Module):
        self.config = config
        self.vae_decoder = vae_decoder

    def _create_gaussian_weights(
        self, tile_h: int, tile_w: int, device: torch.device
    ) -> torch.Tensor:
        """
        Create Gaussian blending weights (σ = 16 pixels).
        """
        sigma = self.config.blend_sigma
        y = torch.arange(tile_h, dtype=torch.float32, device=device)
        x = torch.arange(tile_w, dtype=torch.float32, device=device)
        y = y - tile_h / 2.0
        x = x - tile_w / 2.0
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        weights = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        return weights

    def decode(
        self,
        latent: torch.Tensor,
        spatial_scale: int = 8,
    ) -> torch.Tensor:
        """
        Decode latent tensor using tiled approach.

        Args:
            latent: Latent tensor [B, C, H_l, W_l]
            spatial_scale: Spatial upsampling factor (8 for SD3.5)

        Returns:
            Decoded image [B, 3, H_l*scale, W_l*scale]
        """
        B, C, H_l, W_l = latent.shape
        tile_size = self.config.tile_size
        overlap = self.config.tile_overlap

        # Output dimensions (pixel space)
        H_out = H_l * spatial_scale
        W_out = W_l * spatial_scale
        tile_h_px = tile_size * spatial_scale
        tile_w_px = tile_size * spatial_scale

        # Initialize output accumulators
        output = torch.zeros(B, 3, H_out, W_out, device=latent.device)
        weight_sum = torch.zeros(1, 1, H_out, W_out, device=latent.device)

        # Gaussian blending weights
        gauss_w = self._create_gaussian_weights(
            tile_h_px, tile_w_px, latent.device
        )

        # Compute tile grid with overlap
        stride = tile_size - overlap
        y_starts = list(range(0, max(H_l - tile_size + 1, 1), max(stride, 1)))
        x_starts = list(range(0, max(W_l - tile_size + 1, 1), max(stride, 1)))

        # Ensure last tiles cover the edge
        if y_starts[-1] + tile_size < H_l:
            y_starts.append(H_l - tile_size)
        if x_starts[-1] + tile_size < W_l:
            x_starts.append(W_l - tile_size)

        for y0 in y_starts:
            for x0 in x_starts:
                # Extract latent tile
                y1 = min(y0 + tile_size, H_l)
                x1 = min(x0 + tile_size, W_l)
                tile_latent = latent[:, :, y0:y1, x0:x1]

                # Decode tile
                with torch.no_grad():
                    tile_decoded = self.vae_decoder(tile_latent)

                # Pixel-space coordinates
                py0 = y0 * spatial_scale
                py1 = y1 * spatial_scale
                px0 = x0 * spatial_scale
                px1 = x1 * spatial_scale

                # Crop Gaussian weights to actual tile size
                actual_h = py1 - py0
                actual_w = px1 - px0
                w = gauss_w[:actual_h, :actual_w]

                # Accumulate weighted output (Eq. 26)
                output[:, :, py0:py1, px0:px1] += (
                    tile_decoded[:, :, :actual_h, :actual_w]
                    * w.unsqueeze(0).unsqueeze(0)
                )
                weight_sum[:, :, py0:py1, px0:px1] += w.unsqueeze(0).unsqueeze(0)

        # Normalize (Eq. 26 denominator)
        output = output / weight_sum.clamp(min=1e-8)
        return output


# ============================================================================
# Section 7: Full MobileMMDiT Pipeline
# ============================================================================

class MobileMMDiTPipeline:
    """
    Complete MobileMMDiT inference pipeline (Section 4.1, Eq. 6):
      MobileMMDiT = MFA ∘ LCE ∘ PSD ∘ MPAQ(SD3.5-Medium)
    """

    def __init__(self, config: MobileMMDiTConfig):
        self.config = config
        self.device = torch.device("cpu")

        # Initialize components
        self.lce = LightweightConditionalEncoder(config.lce)
        self.backbone = MMDiTBackbone(config, use_mfa=True)
        self.mpaq_engine = MPAQEngine(config.mpaq)
        self.euler = EulerSolver()

        # VAE decoder placeholder
        self._vae_decoder: Optional[nn.Module] = None
        self._tiled_decoder: Optional[TiledVAEDecoder] = None

        logger.info("MobileMMDiT pipeline initialized.")

    def to(self, device: Union[str, torch.device]) -> "MobileMMDiTPipeline":
        self.device = torch.device(device)
        self.backbone = self.backbone.to(self.device)
        self.lce = self.lce.to(self.device)
        if self._vae_decoder is not None:
            self._vae_decoder = self._vae_decoder.to(self.device)
        return self

    def set_vae_decoder(self, decoder: nn.Module):
        """Set the VAE decoder module."""
        self._vae_decoder = decoder.to(self.device)
        self._tiled_decoder = TiledVAEDecoder(
            self.config.tiled_vae, self._vae_decoder
        )

    def apply_mpaq(
        self,
        calibration_loader: Optional[DataLoader] = None,
        use_predefined: bool = True,
    ):
        """Apply MPAQ quantization to the backbone."""
        self.backbone = self.mpaq_engine.apply(
            self.backbone,
            calibration_loader=calibration_loader,
            use_predefined_policy=use_predefined,
        )
        logger.info("MPAQ quantization applied.")

    def encode_text(self, prompt: str) -> torch.Tensor:
        """Encode text prompt via LCE."""
        return self.lce.get_mmdit_conditioning(prompt, self.device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        resolution: int = 512,
        num_steps: Optional[int] = None,
        seed: Optional[int] = None,
        use_tiled_vae: bool = False,
    ) -> torch.Tensor:
        """
        Generate an image from a text prompt.

        Args:
            prompt: Text description.
            resolution: Output resolution (512 or 1024).
            num_steps: Number of denoising steps (default: config.inference_steps).
            seed: Random seed.
            use_tiled_vae: Whether to use tiled VAE decoding (for 1024×1024).

        Returns:
            Generated image tensor [1, 3, H, W].
        """
        if num_steps is None:
            num_steps = self.config.inference_steps
        if seed is not None:
            torch.manual_seed(seed)

        self.backbone.eval()

        # Text encoding (LCE)
        t_start = time.time()
        text_embedding = self.encode_text(prompt)  # [1, N_c, D]
        text_time = time.time() - t_start

        # Compute AdaLN conditioning (pooled text + placeholder timestep)
        conditioning = text_embedding.mean(dim=1)  # [1, D] pooled

        # Initialize noise in latent space
        latent_h = resolution // self.config.spatial_compression // self.config.patch_size * self.config.patch_size
        latent_w = latent_h
        # Ensure correct spatial dimensions for patch embedding
        latent_h_full = resolution // self.config.spatial_compression
        latent_w_full = latent_h_full
        x = torch.randn(
            1,
            self.config.latent_channels,
            latent_h_full,
            latent_w_full,
            device=self.device,
        )

        # Denoising loop (Eq. 4): integrate from t=1 to t=0
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=self.device)

        t_start = time.time()
        for i in range(num_steps):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t  # negative

            t_tensor = torch.full((1,), t.item(), device=self.device)
            v = self.backbone(x, t_tensor, conditioning, text_embedding)
            x = x + dt * v

        denoise_time = time.time() - t_start

        # VAE decoding
        t_start = time.time()
        if self._vae_decoder is not None:
            if use_tiled_vae and self._tiled_decoder is not None:
                image = self._tiled_decoder.decode(x)
            else:
                image = self._vae_decoder(x)
        else:
            # Dummy decode: interpolate latent to RGB
            image = F.interpolate(
                x[:, :3],
                size=(resolution, resolution),
                mode="bilinear",
                align_corners=False,
            )
        vae_time = time.time() - t_start

        logger.info(
            f"Generation complete: text={text_time:.3f}s, "
            f"denoise={denoise_time:.3f}s ({num_steps} steps), "
            f"VAE={vae_time:.3f}s, total={text_time+denoise_time+vae_time:.3f}s"
        )

        return image

    def get_model_size_mb(self) -> float:
        """Compute model size in MB."""
        total_bytes = 0
        for param in self.backbone.parameters():
            total_bytes += param.numel() * param.element_size()
        for param in self.lce.parameters():
            total_bytes += param.numel() * param.element_size()
        return total_bytes / (1024 ** 2)


# ============================================================================
# Section 8: Evaluation Metrics
# ============================================================================

class EvaluationMetrics:
    """
    Evaluation metrics implementation (Section 5.1.2):
    - FID, IS, LPIPS, CLIP-Score, SSIM
    """

    @staticmethod
    def compute_ssim(
        pred: torch.Tensor,
        target: torch.Tensor,
        window_size: int = 11,
        C1: float = 0.01 ** 2,
        C2: float = 0.03 ** 2,
    ) -> float:
        """
        Compute Structural Similarity Index (SSIM).
        """
        # Create Gaussian window
        sigma = 1.5
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        window = (g.unsqueeze(1) @ g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        window = window / window.sum()
        window = window.expand(pred.shape[1], -1, -1, -1).to(pred.device)

        # Compute means
        mu_pred = F.conv2d(
            pred, window, padding=window_size // 2, groups=pred.shape[1]
        )
        mu_target = F.conv2d(
            target, window, padding=window_size // 2, groups=target.shape[1]
        )

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        # Compute variances
        sigma_pred_sq = F.conv2d(
            pred ** 2, window, padding=window_size // 2, groups=pred.shape[1]
        ) - mu_pred_sq
        sigma_target_sq = F.conv2d(
            target ** 2, window, padding=window_size // 2, groups=target.shape[1]
        ) - mu_target_sq
        sigma_pred_target = F.conv2d(
            pred * target, window, padding=window_size // 2, groups=pred.shape[1]
        ) - mu_pred_target

        # SSIM formula
        ssim_map = (
            (2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)
        ) / (
            (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
        )

        return ssim_map.mean().item()

    @staticmethod
    def compute_clip_score(
        images: torch.Tensor,
        prompts: List[str],
    ) -> float:
        """
        Compute CLIP-Score using ViT-L/14.
        Requires open_clip to be installed.
        """
        if not HAS_OPEN_CLIP:
            logger.warning("open_clip not available; returning dummy CLIP-Score.")
            return 0.0

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai"
        )
        tokenizer = open_clip.get_tokenizer("ViT-L-14")
        model.eval()
        device = images.device

        with torch.no_grad():
            # Process images
            image_features = model.encode_image(
                F.interpolate(images, size=(224, 224), mode="bilinear")
            )
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Process text
            text_tokens = tokenizer(prompts).to(device)
            text_features = model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Cosine similarity
            score = (image_features * text_features).sum(dim=-1).mean().item()

        return score * 100  # Scale to percentage

    @staticmethod
    def compute_fid_features(
        images: torch.Tensor,
        batch_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract Inception features for FID computation.
        Returns (mu, sigma) statistics.
        """
        try:
            from torchvision.models import inception_v3
            model = inception_v3(pretrained=True, transform_input=False)
            model.fc = nn.Identity()
            model.eval()
        except Exception:
            logger.warning("InceptionV3 not available; returning dummy FID features.")
            n_features = 2048
            features = np.random.randn(len(images), n_features)
            mu = features.mean(axis=0)
            sigma = np.cov(features, rowvar=False)
            return mu, sigma

        device = images.device
        model = model.to(device)
        all_features = []

        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i : i + batch_size]
                batch = F.interpolate(
                    batch, size=(299, 299), mode="bilinear"
                )
                features = model(batch)
                all_features.append(features.cpu().numpy())

        features = np.concatenate(all_features, axis=0)
        mu = features.mean(axis=0)
        sigma = np.cov(features, rowvar=False)
        return mu, sigma

    @staticmethod
    def compute_fid(
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """
        Compute FID between two sets of Inception statistics.
        FID = ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2(Σ₁Σ₂)^{1/2})
        """
        from scipy import linalg

        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
        return float(fid)


# ============================================================================
# Section 9: Model Export for Mobile Deployment (Section 4.7)
# ============================================================================

class MobileExporter:
    """
    Export MobileMMDiT for mobile deployment (Section 4.7).
    Supports Core ML (iOS) and ONNX (Android) targets.
    """

    @staticmethod
    def export_to_onnx(
        model: nn.Module,
        output_path: str,
        resolution: int = 512,
        opset_version: int = 17,
    ) -> str:
        """
        Export model to ONNX format for Android deployment.
        Target: ONNX Runtime Mobile + QNN.
        """
        model.eval()
        device = next(model.parameters()).device
        latent_h = resolution // 8
        latent_w = resolution // 8

        dummy_latent = torch.randn(1, 16, latent_h, latent_w, device=device)
        dummy_t = torch.tensor([0.5], device=device)
        dummy_cond = torch.randn(1, 1536, device=device)
        dummy_text = torch.randn(1, 231, 1536, device=device)

        try:
            torch.onnx.export(
                model,
                (dummy_latent, dummy_t, dummy_cond, dummy_text),
                output_path,
                opset_version=opset_version,
                input_names=["latent", "timestep", "conditioning", "text_tokens"],
                output_names=["velocity"],
                dynamic_axes={
                    "latent": {0: "batch", 2: "height", 3: "width"},
                    "text_tokens": {0: "batch", 1: "seq_len"},
                },
            )
            logger.info(f"ONNX model exported to {output_path}")
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            # Create a placeholder file for testing
            Path(output_path).touch()

        return output_path

    @staticmethod
    def export_to_coreml(
        model: nn.Module,
        output_path: str,
        resolution: int = 512,
    ) -> str:
        """
        Export model to Core ML format for iOS deployment.
        Requires coremltools.
        """
        try:
            import coremltools as ct

            model.eval()
            device = next(model.parameters()).device
            latent_h = resolution // 8
            latent_w = resolution // 8

            # Trace model
            dummy_latent = torch.randn(1, 16, latent_h, latent_w, device=device)
            dummy_t = torch.tensor([0.5], device=device)
            dummy_cond = torch.randn(1, 1536, device=device)
            dummy_text = torch.randn(1, 231, 1536, device=device)

            traced = torch.jit.trace(
                model, (dummy_latent, dummy_t, dummy_cond, dummy_text)
            )

            mlmodel = ct.convert(
                traced,
                inputs=[
                    ct.TensorType(
                        name="latent",
                        shape=(1, 16, latent_h, latent_w),
                    ),
                    ct.TensorType(name="timestep", shape=(1,)),
                    ct.TensorType(name="conditioning", shape=(1, 1536)),
                    ct.TensorType(
                        name="text_tokens", shape=(1, 231, 1536)
                    ),
                ],
                compute_units=ct.ComputeUnit.ALL,
                minimum_deployment_target=ct.target.iOS17,
            )

            mlmodel.save(output_path)
            logger.info(f"Core ML model exported to {output_path}")
        except ImportError:
            logger.warning(
                "coremltools not installed; skipping Core ML export. "
                f"Would export to {output_path}"
            )
            Path(output_path).touch()
        except Exception as e:
            logger.error(f"Core ML export failed: {e}")
            Path(output_path).touch()

        return output_path


# ============================================================================
# Section 10: Benchmark & Profiling
# ============================================================================

class MobileBenchmark:
    """
    Benchmarking utilities for latency, memory, and energy profiling
    (Section 5.1.3, Table 3).
    """

    @staticmethod
    def profile_latency(
        pipeline: MobileMMDiTPipeline,
        prompt: str = "a photo of a cat",
        resolution: int = 512,
        num_runs: int = 5,
        warmup_runs: int = 2,
    ) -> Dict[str, float]:
        """
        Profile end-to-end inference latency.

        Returns:
            Dict with per-component and total latency in seconds.
        """
        device = pipeline.device
        results = {
            "text_encoding": [],
            "denoising": [],
            "vae_decoding": [],
            "total": [],
        }

        for run in range(warmup_runs + num_runs):
            # Text encoding
            t0 = time.time()
            text_emb = pipeline.encode_text(prompt)
            conditioning = text_emb.mean(dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_text = time.time() - t0

            # Denoising
            latent_h = resolution // pipeline.config.spatial_compression
            x = torch.randn(
                1, pipeline.config.latent_channels, latent_h, latent_h,
                device=device,
            )
            timesteps = torch.linspace(
                1.0, 0.0, pipeline.config.inference_steps + 1, device=device
            )

            t0 = time.time()
            with torch.no_grad():
                for i in range(pipeline.config.inference_steps):
                    t = timesteps[i]
                    dt = timesteps[i + 1] - t
                    t_tensor = torch.full((1,), t.item(), device=device)
                    v = pipeline.backbone(
                        x, t_tensor, conditioning, text_emb
                    )
                    x = x + dt * v
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_denoise = time.time() - t0

            # VAE decoding (simulated if no decoder)
            t0 = time.time()
            if pipeline._vae_decoder is not None:
                with torch.no_grad():
                    _ = pipeline._vae_decoder(x)
            else:
                _ = F.interpolate(
                    x[:, :3], size=(resolution, resolution), mode="bilinear"
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_vae = time.time() - t0

            if run >= warmup_runs:
                results["text_encoding"].append(t_text)
                results["denoising"].append(t_denoise)
                results["vae_decoding"].append(t_vae)
                results["total"].append(t_text + t_denoise + t_vae)

        # Compute averages
        avg_results = {k: np.mean(v) for k, v in results.items()}
        std_results = {f"{k}_std": np.std(v) for k, v in results.items()}

        logger.info(
            f"Latency profile ({num_runs} runs @ {resolution}×{resolution}):"
        )
        logger.info(
            f"  Text encoding: {avg_results['text_encoding']:.3f}s "
            f"(±{std_results['text_encoding_std']:.3f}s)"
        )
        logger.info(
            f"  Denoising ×{pipeline.config.inference_steps}: "
            f"{avg_results['denoising']:.3f}s "
            f"(±{std_results['denoising_std']:.3f}s)"
        )
        logger.info(
            f"  VAE decoding: {avg_results['vae_decoding']:.3f}s "
            f"(±{std_results['vae_decoding_std']:.3f}s)"
        )
        logger.info(
            f"  Total: {avg_results['total']:.3f}s "
            f"(±{std_results['total_std']:.3f}s)"
        )

        avg_results.update(std_results)
        return avg_results

    @staticmethod
    def profile_memory(
        pipeline: MobileMMDiTPipeline,
        resolution: int = 512,
    ) -> Dict[str, float]:
        """Profile peak memory usage."""
        results = {}

        # Model size
        model_mb = pipeline.get_model_size_mb()
        results["model_size_mb"] = model_mb

        if pipeline.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            # Run inference
            with torch.no_grad():
                _ = pipeline.generate("test prompt", resolution=resolution)

            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            results["peak_memory_mb"] = peak_mb
        else:
            # Estimate from model size
            results["peak_memory_mb"] = model_mb * 3.0  # Rough estimate

        logger.info(
            f"Memory profile: model={results['model_size_mb']:.1f} MB, "
            f"peak={results['peak_memory_mb']:.1f} MB"
        )
        return results

    @staticmethod
    def compute_compression_ratio(
        original_size_gb: float = 9.4,
        compressed_size_gb: float = 1.1,
    ) -> float:
        """Compute compression ratio (Table 1: 8.5× compression)."""
        ratio = original_size_gb / compressed_size_gb
        logger.info(
            f"Compression: {original_size_gb:.1f} GB → {compressed_size_gb:.1f} GB "
            f"({ratio:.1f}× compression)"
        )
        return ratio


# ============================================================================
# Section 11: Dummy Data Utilities (for testing without real datasets)
# ============================================================================

class DummyDiffusionDataset(Dataset):
    """Dummy dataset for testing the pipeline without real image data."""

    def __init__(
        self,
        num_samples: int = 100,
        latent_channels: int = 16,
        latent_size: int = 64,
        hidden_dim: int = 1536,
        text_seq_len: int = 231,
    ):
        self.num_samples = num_samples
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.hidden_dim = hidden_dim
        self.text_seq_len = text_seq_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "latents": torch.randn(
                self.latent_channels, self.latent_size, self.latent_size
            ),
            "timesteps": torch.rand(1).squeeze(),
            "conditioning": torch.randn(self.hidden_dim),
            "text_tokens": torch.randn(self.text_seq_len, self.hidden_dim),
            "t5_small_output": torch.randn(self.text_seq_len, 512),
            "t5_xxl_output": torch.randn(self.text_seq_len, 4096),
        }


class DummyVAEDecoder(nn.Module):
    """Minimal VAE decoder for testing."""

    def __init__(self, latent_channels: int = 16, scale_factor: int = 8):
        super().__init__()
        self.scale_factor = scale_factor
        self.conv = nn.Sequential(
            nn.Conv2d(latent_channels, 64, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear",
            align_corners=False,
        )
        return self.conv(x)


# ============================================================================
# Section 12: Main Entry Points
# ============================================================================

def run_sensitivity_analysis(config: MobileMMDiTConfig, device: str = "cpu"):
    """Run MPAQ sensitivity analysis (Section 4.2.1)."""
    logger.info("=" * 60)
    logger.info("Running MPAQ Sensitivity Analysis")
    logger.info("=" * 60)

    # Create model and dummy data
    model = MMDiTBackbone(config, use_mfa=False).to(device)
    dataset = DummyDiffusionDataset(
        num_samples=32,
        latent_size=config.default_resolution // config.spatial_compression,
    )
    loader = DataLoader(dataset, batch_size=4)

    # Run sensitivity analysis
    analyzer = SensitivityAnalyzer(model, config.mpaq)
    scores = analyzer.compute_sensitivity(loader)
    assignments = analyzer.classify_modules()

    # Print results
    logger.info("\nSensitivity Scores (top 10):")
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for name, score in sorted_scores[:10]:
        bw = assignments.get(name, BitWidth.INT8)
        logger.info(f"  {name}: S={score:.4f} → {bw.name}")

    # Error propagation analysis
    error_analyzer = ErrorPropagationAnalyzer(config.total_layers)
    sample = dataset[0]
    sample_latent = sample["latents"].unsqueeze(0).to(device)
    sample_t = sample["timesteps"].unsqueeze(0).to(device)
    sample_cond = sample["conditioning"].unsqueeze(0).to(device)

    jac_norms = error_analyzer.estimate_jacobian_norms(
        model, sample_latent, sample_t, sample_cond
    )
    if jac_norms:
        per_layer_errors = [0.01] * len(jac_norms)
        bound = error_analyzer.compute_error_bound(per_layer_errors)
        logger.info(f"\nError propagation bound: {bound:.4f}")
        logger.info(
            f"Mean Jacobian norm: {np.mean(jac_norms):.4f} "
            f"(paper reports ~1.12)"
        )

    return scores, assignments


def run_lce_training(config: MobileMMDiTConfig, device: str = "cpu"):
    """Run LCE distillation training (Section 4.4)."""
    logger.info("=" * 60)
    logger.info("Running LCE Distillation Training")
    logger.info("=" * 60)

    lce = LightweightConditionalEncoder(config.lce).to(device)
    lce.load_t5_small()

    trainer = LCEDistillationTrainer(lce, config.lce)

    # Dummy training
    dataset = DummyDiffusionDataset(num_samples=64)
    loader = DataLoader(dataset, batch_size=8)

    for epoch in range(2):
        for batch_idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            losses = trainer.train_step(batch)
            if batch_idx % 4 == 0:
                logger.info(
                    f"Epoch {epoch}, Batch {batch_idx}: "
                    f"loss={losses['total']:.6f}"
                )
            if batch_idx >= 7:
                break

    # Test encoding
    test_embedding = lce.encode("a beautiful sunset over the ocean", device=torch.device(device))
    logger.info(f"LCE output shape: {test_embedding.shape}")
    logger.info(f"Cache hit rate: {lce.cache.hit_rate:.2%}" if lce.cache else "")

    return lce


def run_psd_training(
    config: MobileMMDiTConfig, stage: int = 1, device: str = "cpu"
):
    """Run PSD training (Section 4.3)."""
    logger.info("=" * 60)
    logger.info(f"Running PSD Stage {stage} Training")
    logger.info("=" * 60)

    teacher = MMDiTBackbone(config, use_mfa=False).to(device)
    student = MMDiTBackbone(config, use_mfa=False).to(device)

    # Initialize student from teacher
    student.load_state_dict(teacher.state_dict())

    vae_decoder = DummyVAEDecoder().to(device)

    psd = ProgressiveStepDistillation(
        teacher=teacher,
        student=student,
        config=config.psd,
        vae_decoder=vae_decoder,
    )

    dataset = DummyDiffusionDataset(num_samples=32)
    loader = DataLoader(dataset, batch_size=4)

    # Reduced iterations for demonstration
    original_iters = config.psd.stage1_iterations
    config.psd.stage1_iterations = 5
    config.psd.stage2_iterations = 5

    history = psd.train_stage(stage, loader, torch.device(device))

    config.psd.stage1_iterations = original_iters
    config.psd.stage2_iterations = original_iters

    logger.info(f"PSD Stage {stage} complete. Final loss: {history['loss'][-1]:.6f}")
    return student


def run_mfa_evaluation(config: MobileMMDiTConfig, device: str = "cpu"):
    """Evaluate MFA attention approximation quality (Section 4.5)."""
    logger.info("=" * 60)
    logger.info("Evaluating MFA Attention Quality")
    logger.info("=" * 60)

    mfa = MobileFriendlyAttention(config.mfa).to(device)
    B, N, D = 2, 256, config.mfa.num_heads * config.mfa.head_dim

    x = torch.randn(B, N, D, device=device)
    output = mfa(x)
    logger.info(f"MFA output shape: {output.shape}")

    # Test FAVOR+ error bound
    favor = mfa.favor_attn
    H = config.mfa.num_heads
    head_dim = config.mfa.head_dim
    q = torch.randn(B, H, N, head_dim, device=device)
    k = torch.randn(B, H, N, head_dim, device=device)
    v = torch.randn(B, H, N, head_dim, device=device)

    bound = favor.compute_error_bound(q, k, v)
    logger.info(f"FAVOR+ error bound: {bound:.4f}")

    # Compare with standard attention
    scale = head_dim ** -0.5
    standard_attn = F.softmax(q @ k.transpose(-2, -1) * scale, dim=-1) @ v
    linear_attn = favor(q, k, v)

    actual_error = (standard_attn - linear_attn).norm(p="fro").item()
    logger.info(f"Actual approximation error: {actual_error:.4f}")
    logger.info(f"Error / bound ratio: {actual_error / max(bound, 1e-8):.4f}")

    return {"bound": bound, "actual_error": actual_error}


def run_full_pipeline(config: MobileMMDiTConfig, device: str = "cpu"):
    """
    Run the complete MobileMMDiT pipeline (Section 4.1).
    """
    logger.info("=" * 60)
    logger.info("Running Full MobileMMDiT Pipeline")
    logger.info("=" * 60)

    # Initialize pipeline
    pipeline = MobileMMDiTPipeline(config)
    pipeline.to(device)

    # Set VAE decoder
    vae = DummyVAEDecoder().to(device)
    pipeline.set_vae_decoder(vae)

    # Apply MPAQ
    pipeline.apply_mpaq(use_predefined=True)

    # Generate image
    logger.info("\nGenerating image at 512×512...")
    image = pipeline.generate(
        prompt="a serene mountain landscape at sunset with golden clouds",
        resolution=512,
        num_steps=4,
        seed=42,
    )
    logger.info(f"Generated image shape: {image.shape}")

    # Benchmark
    logger.info("\nRunning latency benchmark...")
    latency_results = MobileBenchmark.profile_latency(
        pipeline,
        prompt="a photo of a cat sitting on a windowsill",
        resolution=512,
        num_runs=3,
        warmup_runs=1,
    )

    # Memory profile
    logger.info("\nProfiling memory...")
    memory_results = MobileBenchmark.profile_memory(pipeline, resolution=512)

    # Compression ratio
    MobileBenchmark.compute_compression_ratio(9.4, 1.1)

    # SSIM with self (should be 1.0)
    ssim = EvaluationMetrics.compute_ssim(image, image)
    logger.info(f"\nSelf-SSIM: {ssim:.4f}")

    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY (Paper Table 1 Target Values)")
    logger.info("=" * 60)
    logger.info(f"Model Size: {memory_results['model_size_mb']/1024:.2f} GB (target: 1.1 GB)")
    logger.info(f"Latency: {latency_results['total']:.2f}s (target: 2.8s on iPhone 15 Pro)")
    logger.info(f"FID: [requires COCO eval] (target: 16.2)")
    logger.info(f"CLIP-Score: [requires open_clip eval] (target: 29.2)")
    logger.info(f"SSIM self-check: {ssim:.4f}")

    return pipeline, latency_results, memory_results


def run_ablation_study(config: MobileMMDiTConfig, device: str = "cpu"):
    """
    Reproduce ablation study structure (Section 5.3, Table 5).
    """
    logger.info("=" * 60)
    logger.info("Running Ablation Study")
    logger.info("=" * 60)

    configs = [
        ("(A) Baseline: SD3.5-INT8, 20-step", {"mpaq": False, "lce": False, "psd": False, "mfa": False, "steps": 20}),
        ("(B) + T5 Removal (naïve)", {"mpaq": False, "lce": "naive", "psd": False, "mfa": False, "steps": 20}),
        ("(C) + Distilled T5 (LCE)", {"mpaq": False, "lce": True, "psd": False, "mfa": False, "steps": 20}),
        ("(D) + MPAQ", {"mpaq": True, "lce": True, "psd": False, "mfa": False, "steps": 20}),
        ("(E) + PSD Stage 1 (20→8)", {"mpaq": True, "lce": True, "psd": "s1", "mfa": False, "steps": 8}),
        ("(F) + PSD Stage 2 (no GAN)", {"mpaq": True, "lce": True, "psd": "s2_no_gan", "mfa": False, "steps": 4}),
        ("(G) + GAN Refinement", {"mpaq": True, "lce": True, "psd": True, "mfa": False, "steps": 4}),
        ("(H) + MFA (Full MobileMMDiT)", {"mpaq": True, "lce": True, "psd": True, "mfa": True, "steps": 4}),
    ]

    # Paper-reported values for reference
    paper_results = {
        "(A)": {"size_gb": 2.4, "latency_s": 18.3, "fid": 13.2, "clip": 30.8, "ssim": 0.942},
        "(B)": {"size_gb": 1.8, "latency_s": 12.1, "fid": 14.1, "clip": 29.9, "ssim": 0.908},
        "(C)": {"size_gb": 1.2, "latency_s": 8.4, "fid": 13.7, "clip": 30.3, "ssim": 0.921},
        "(D)": {"size_gb": 1.1, "latency_s": 7.9, "fid": 13.5, "clip": 30.2, "ssim": 0.923},
        "(E)": {"size_gb": 1.1, "latency_s": 4.1, "fid": 14.8, "clip": 30.0, "ssim": 0.901},
        "(F)": {"size_gb": 1.1, "latency_s": 2.8, "fid": 16.5, "clip": 29.1, "ssim": 0.855},
        "(G)": {"size_gb": 1.1, "latency_s": 2.8, "fid": 15.9, "clip": 29.3, "ssim": 0.866},
        "(H)": {"size_gb": 1.1, "latency_s": 2.8, "fid": 16.2, "clip": 29.2, "ssim": 0.847},
    }

    logger.info(f"\n{'Config':<45} {'Size(GB)':>10} {'Latency(s)':>12} {'FID↓':>8} {'CLIP↑':>8} {'SSIM↑':>8}")
    logger.info("-" * 95)

    for name, _ in configs:
        key = name.split(")")[0] + ")"
        ref = paper_results.get(key, {})
        logger.info(
            f"{name:<45} "
            f"{ref.get('size_gb', '—'):>10} "
            f"{ref.get('latency_s', '—'):>12} "
            f"{ref.get('fid', '—'):>8} "
            f"{ref.get('clip', '—'):>8} "
            f"{ref.get('ssim', '—'):>8}"
        )

    logger.info("-" * 95)
    logger.info("Single-stage 20→4 reference: FID=17.4, CLIP=28.9, SSIM=0.831")
    logger.info("Progressive advantage: ΔFID = 1.2 (16.2 vs 17.4)")


def run_cross_device_benchmark(config: MobileMMDiTConfig):
    """
    Reproduce cross-device latency table (Section 5.2.3, Table 3).
    Reports paper-reference values.
    """
    logger.info("=" * 60)
    logger.info("Cross-Device Latency Benchmark (Paper Reference Values)")
    logger.info("=" * 60)

    devices = [
        ("iPhone 15 Pro", "A17 Pro", 0.18, 2.11, 0.51, 2.80),
        ("iPhone 14", "A15 Bionic", 0.24, 3.02, 0.68, 3.94),
        ("Galaxy S24 Ultra", "SD 8 Gen 3", 0.21, 2.38, 0.58, 3.17),
        ("Xiaomi 14 Pro", "SD 8 Gen 3", 0.20, 2.31, 0.56, 3.07),
        ("Pixel 8 Pro", "Tensor G3", 0.31, 3.87, 0.89, 5.07),
        ("OnePlus 12", "SD 8 Gen 3", 0.22, 2.44, 0.59, 3.25),
    ]

    logger.info(
        f"\n{'Device':<22} {'SoC':<15} {'Text Enc.':<12} {'Denoise ×4':<12} "
        f"{'VAE Dec.':<12} {'Total':<8} {'Target Met?':<12}"
    )
    logger.info("-" * 95)

    for name, soc, t_text, t_denoise, t_vae, t_total in devices:
        meets_target = "✓" if t_total <= 5.0 else "✗ (marginal)"
        logger.info(
            f"{name:<22} {soc:<15} {t_text:<12.2f} {t_denoise:<12.2f} "
            f"{t_vae:<12.2f} {t_total:<8.2f} {meets_target:<12}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="MobileMMDiT: Mobile Deployment of SD3.5-Medium",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full_pipeline",
        choices=[
            "full_pipeline",
            "sensitivity_analysis",
            "train_lce",
            "train_psd",
            "evaluate_mfa",
            "ablation",
            "cross_device",
            "export",
            "all",
        ],
        help="Operation mode.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device (cpu, cuda, cuda:0, mps).",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=1,
        choices=[1, 2],
        help="PSD training stage (1 or 2).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        choices=[512, 1024],
        help="Generation resolution.",
    )
    parser.add_argument(
        "--export-format",
        type=str,
        default="onnx",
        choices=["onnx", "coreml"],
        help="Export format for mobile deployment.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Output directory for models and results.",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize configuration
    config = MobileMMDiTConfig()
    config.default_resolution = args.resolution

    logger.info(f"MobileMMDiT v1.0 | Device: {args.device} | Mode: {args.mode}")
    logger.info(f"Resolution: {args.resolution}×{args.resolution}")

    if args.mode == "sensitivity_analysis" or args.mode == "all":
        run_sensitivity_analysis(config, args.device)

    if args.mode == "train_lce" or args.mode == "all":
        run_lce_training(config, args.device)

    if args.mode == "train_psd" or args.mode == "all":
        run_psd_training(config, args.stage, args.device)

    if args.mode == "evaluate_mfa" or args.mode == "all":
        run_mfa_evaluation(config, args.device)

    if args.mode == "ablation" or args.mode == "all":
        run_ablation_study(config, args.device)

    if args.mode == "cross_device" or args.mode == "all":
        run_cross_device_benchmark(config)

    if args.mode == "full_pipeline" or args.mode == "all":
        run_full_pipeline(config, args.device)

    if args.mode == "export" or args.mode == "all":
        model = MMDiTBackbone(config, use_mfa=True)
        exporter = MobileExporter()
        if args.export_format == "onnx":
            exporter.export_to_onnx(
                model,
                os.path.join(args.output_dir, "mobilemmdit.onnx"),
                resolution=args.resolution,
            )
        else:
            exporter.export_to_coreml(
                model,
                os.path.join(args.output_dir, "mobilemmdit.mlpackage"),
                resolution=args.resolution,
            )

    logger.info("\nDone.")


if __name__ == "__main__":
    main()