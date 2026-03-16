#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
M2PHFE: Multi-scale Multi-Pathway Hierarchical Feature Extraction
for Race-Aware Facial Component Parsing
================================================================================

Architecture Overview
---------------------
M2PHFE is a fully convolutional segmentation network designed for
race-conditioned facial component parsing. The model decomposes the
prediction task into three concurrent pathways that are fused
hierarchically before progressive decoding:

  (i)   A multi-scale feature pyramid that extracts semantically rich
        representations at four spatial resolutions.
  (ii)  A race-aware encoder that produces a compact race probability
        distribution and a continuous race embedding from the input image.
  (iii) A multi-scale component encoder that captures fine-grained
        structural detail of facial constituents at full input resolution.

Hierarchical gated fusion integrates the race embedding into each pyramid
scale, producing race-conditioned feature maps that are decoded by a
progressive upsampling decoder. Race modulation is applied at every
decoder stage through an adaptive dual-path attention mechanism.
Deep supervision via auxiliary prediction heads at 1/16 and 1/8 scales
further regularises training.

Module Inventory
----------------
  ConvBNReLU                 Standard convolution building block
  DepthwiseSeparableConv     Lightweight depthwise-separable convolution
  ResidualBlock              Residual learning block with optional downsampling
  ChannelAttentionModule     CBAM-style dual-pool channel attention
  SpatialAttentionModule     CBAM-style spatial attention
  DualPathAttentionModule    Channel + spatial + race-modulation attention
  RaceGuidedDecoderBlock     Decoder block with explicit race conditioning
  MultiPathSkipFusion        Skip-connection fusion from component pathway
  MultiScalePyramidExtractor Shared backbone; produces four-scale feature maps
  RaceAwareEncoder           Race-discriminative global feature encoder
  MultiScaleComponentEncoder Parallel multi-kernel fine-detail encoder
  HierarchicalGatedFusion    Gated race-pyramid fusion at a single scale
  ProgressiveSegDecoder      Four-stage progressive upsampling decoder
  M2PHFE                     Full M2PHFE segmentation network

Class Label Convention
----------------------
  Classes 0 – 54  : race-specific facial components (R races × K components)
                    label c = r · K + k  for race r ∈ {0,…,R−1},
                    component k ∈ {0,…,K−1}
  Class 55        : background
  Total           : C = R · K + 1 = 56 (default: R=5, K=11)
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import math


# ============================================================================
# SECTION 1  Core Building Blocks
# ============================================================================

class ConvBNReLU(nn.Module):
    """
    Atomic convolution block: Conv2d → BatchNorm2d → ReLU.

    Serves as the elementary feature transformation unit throughout M2PHFE.
    All convolutional layers in the network are composed from this block
    unless a specific variant (depthwise-separable, residual) is required.

    Args:
        in_channels  (int): Number of input feature channels.
        out_channels (int): Number of output feature channels.
        kernel_size  (int): Convolution kernel size. Default: 3.
        stride       (int): Convolution stride. Default: 1.
        padding      (int): Zero-padding added to input borders. Default: 1.
        dilation     (int): Dilation factor for the convolution. Default: 1.
        groups       (int): Number of blocked connections. Default: 1.

    Returns:
        torch.Tensor: Shape identical to the spatially-transformed input,
                      with ``out_channels`` channels.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1,
                 padding: int = 1, dilation: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride, padding, dilation, groups, bias=False
        )
        self.bn   = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise-separable convolution: depthwise → pointwise → BN → ReLU.

    Factorises a standard convolution into a channel-wise spatial filter
    (depthwise, groups = C_in) followed by a 1×1 channel mixer (pointwise),
    reducing the parameter count by a factor of approximately 1/C_in + 1/k²
    relative to a full convolution of equal capacity.

    Employed within ``MultiScaleComponentEncoder`` to extract multi-kernel
    component features at minimal computational cost.

    Args:
        in_channels  (int): Number of input feature channels.
        out_channels (int): Number of output feature channels.
        kernel_size  (int): Depthwise kernel size. Default: 3.
        stride       (int): Stride of the depthwise convolution. Default: 1.
        padding      (int): Padding for the depthwise convolution. Default: 1.

    Returns:
        torch.Tensor: Feature map with shape (B, out_channels, H', W').
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            stride, padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn        = nn.BatchNorm2d(out_channels)
        self.relu      = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class ResidualBlock(nn.Module):
    """
    Pre-activated residual block with optional projection shortcut.

    Implements the building unit

        F(x) = ReLU( Conv–BN–ReLU–Conv–BN(x) + shortcut(x) ),

    where ``shortcut`` is an identity map when the spatial resolution and
    channel dimensionality are preserved (stride=1, C_in=C_out), or a
    strided 1×1 projection otherwise.

    Setting stride=2 simultaneously halves the spatial resolution and
    doubles the channel count, implementing the transition between
    pyramid stages in ``MultiScalePyramidExtractor``.

    Args:
        in_channels  (int): Number of input channels.
        out_channels (int): Number of output channels.
        stride       (int): Stride of the first convolution. Default: 1.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, 3, stride, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out      = self.conv1(x)
        out      = self.conv2(out)
        out     += self.shortcut(residual)
        return self.relu(out)


# ============================================================================
# SECTION 2  Attention Modules
# ============================================================================

class ChannelAttentionModule(nn.Module):
    """
    Dual-pooling channel attention (CBAM-style) [Woo et al., ECCV 2018].

    Given feature map X ∈ ℝ^{B×C×H×W}, a channel descriptor is computed
    as the element-wise sum of average- and max-pooled excitations:

        M_c(X) = σ( MLP(AvgPool(X)) + MLP(MaxPool(X)) )  ∈ ℝ^{B×C×1×1},

    where MLP denotes a two-layer bottleneck (reduction ratio r) shared
    between both pooling branches.  The output is X ⊙ M_c(X).

    Args:
        channels  (int): Number of input/output channels C.
        reduction (int): Bottleneck reduction ratio r. Default: 16.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out    = self.fc(self.avg_pool(x))
        max_out    = self.fc(self.max_pool(x))
        attention  = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttentionModule(nn.Module):
    """
    Spatial attention for component localisation (CBAM-style) [Woo et al., ECCV 2018].

    A spatial descriptor is constructed by channel-wise average and max
    pooling, concatenated along the channel axis and convolved with a
    single k×k filter:

        M_s(X) = σ( Conv_{k×k}( [AvgPool_C(X); MaxPool_C(X)] ) )  ∈ ℝ^{B×1×H×W},

    where [·;·] denotes concatenation along dim=1.  The output is X ⊙ M_s(X).

    Provides the network with explicit spatial selectivity for localising
    individual facial components within each decoder feature map.

    Args:
        kernel_size (int): Spatial convolution kernel size k. Default: 7.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding    = kernel_size // 2
        self.conv  = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out   = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention  = torch.cat([avg_out, max_out], dim=1)
        attention  = self.sigmoid(self.conv(attention))
        return x * attention


class DualPathAttentionModule(nn.Module):
    """
    Adaptive dual-path attention with race modulation.

    Applies three successive attention transformations to an intermediate
    feature map F ∈ ℝ^{B×C×H×W}:

        Stage 1 — Channel attention:
            F_1 = ChannelAttentionModule(F)

        Stage 2 — Spatial attention:
            F_2 = SpatialAttentionModule(F_1)

        Stage 3 — Race modulation:
            g_r = σ( W_2 · ReLU( W_1 · p_r ) )  ∈ ℝ^{B×C},
            F_3 = F_2 ⊙ g_r,

    where p_r ∈ ℝ^{B×R} is the race probability distribution produced by
    ``RaceAwareEncoder``, W_1 ∈ ℝ^{C×R}, and W_2 ∈ ℝ^{C×C}.

    When ``race_features`` is None, Stage 3 is bypassed and F_2 is
    returned directly (inference-time flexibility).

    Args:
        channels   (int): Feature channel count C.
        num_races  (int): Dimensionality of the race distribution R.
                          Default: 5.

    Args (forward):
        x             (Tensor): Feature map F ∈ ℝ^{B×C×H×W}.
        race_features (Tensor): Race probabilities p_r ∈ ℝ^{B×R}, or None.

    Returns:
        Tensor: Attended features F_3 ∈ ℝ^{B×C×H×W}.
    """

    def __init__(self, channels: int, num_races: int = 5):
        super().__init__()
        self.channel_attn = ChannelAttentionModule(channels)
        self.spatial_attn = SpatialAttentionModule()

        self.race_modulation = nn.Sequential(
            nn.Linear(num_races, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor,
                race_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)

        if race_features is not None:
            race_mod = self.race_modulation(race_features)        # [B, C]
            race_mod = race_mod.unsqueeze(-1).unsqueeze(-1)        # [B, C, 1, 1]
            x        = x * race_mod

        return x


# ============================================================================
# SECTION 3  Race-Guided Decoder Block
# ============================================================================

class RaceGuidedDecoderBlock(nn.Module):
    """
    Race-conditioned decoder block for progressive feature upsampling.

    Each block applies two ConvBNReLU transformations interleaved with a
    ``DualPathAttentionModule`` that receives the race probability vector:

        H = ConvBNReLU_{C_in → C_out}(F_in)
        H = DualPathAttentionModule(H, p_r)
        H = ConvBNReLU_{C_out → C_out}(H)

    Instantiated four times within ``ProgressiveSegDecoder`` at spatial
    scales H/16, H/8, H/4, and H/2, ensuring that the race prior actively
    conditions feature refinement at every decoding resolution.

    Args:
        in_channels  (int): Input channel count C_in.
        out_channels (int): Output channel count C_out.
        num_races    (int): Race distribution dimensionality R.

    Args (forward):
        x          (Tensor): Input features ∈ ℝ^{B×C_in×H'×W'}.
        race_probs (Tensor): Race probabilities p_r ∈ ℝ^{B×R}, or None.

    Returns:
        Tensor: Decoded features ∈ ℝ^{B×C_out×H'×W'}.
    """

    def __init__(self, in_channels: int, out_channels: int, num_races: int):
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, 3, 1, 1)
        self.attn  = DualPathAttentionModule(out_channels, num_races)
        self.conv2 = ConvBNReLU(out_channels, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor,
                race_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.conv1(x)
        x = self.attn(x, race_probs)
        x = self.conv2(x)
        return x


# ============================================================================
# SECTION 4  Multi-Path Skip Fusion
# ============================================================================

class MultiPathSkipFusion(nn.Module):
    """
    Skip-connection fusion of multi-scale component features into the decoder.

    Integrates the full-resolution component feature map
    F_comp ∈ ℝ^{B×C_comp×H×W} produced by ``MultiScaleComponentEncoder``
    into the decoder at the H/2 scale via a learnable downsampling and
    channel-wise concatenation:

        F_down = ConvBNReLU_{stride=2}( F_comp )  ∈ ℝ^{B×C_comp×H/2×W/2}
        F_fused = ConvBNReLU( [ F_down ; F_dec ] )  ∈ ℝ^{B×C_out×H/2×W/2},

    where [·;·] denotes channel concatenation, F_dec ∈ ℝ^{B×C_dec×H/2×W/2}
    is the decoder feature map at H/2, and the fusion block is followed by
    a second ConvBNReLU to mix the concatenated representations.

    Fusing at H/2 preserves fine-grained component boundary information
    (eyelid lines, lip edges, ear outlines) at the highest decoder
    resolution prior to the final prediction.

    Channel dimensions:
        C_comp = 128,  C_dec = 64,  C_comp + C_dec = 192 → C_out = 64.

    Args:
        comp_channels    (int): Channels of the component feature map.
                                Default: 128.
        decoder_channels (int): Channels of the decoder feature map.
                                Default: 64.
        out_channels     (int): Channels of the fused output. Default: 64.

    Args (forward):
        comp_feat    (Tensor): F_comp ∈ ℝ^{B×C_comp×H×W}.
        decoder_feat (Tensor): F_dec  ∈ ℝ^{B×C_dec×H/2×W/2}.

    Returns:
        Tensor: Fused feature map ∈ ℝ^{B×C_out×H/2×W/2}.
    """

    def __init__(self, comp_channels: int = 128,
                 decoder_channels: int = 64,
                 out_channels: int = 64):
        super().__init__()

        self.comp_downsample = ConvBNReLU(
            comp_channels, comp_channels, 3, stride=2, padding=1
        )

        self.fusion = nn.Sequential(
            ConvBNReLU(comp_channels + decoder_channels, out_channels, 3, 1, 1),
            ConvBNReLU(out_channels, out_channels, 3, 1, 1)
        )

    def forward(self, comp_feat: torch.Tensor,
                decoder_feat: torch.Tensor) -> torch.Tensor:
        comp_down = self.comp_downsample(comp_feat)

        if comp_down.shape[2:] != decoder_feat.shape[2:]:
            comp_down = F.interpolate(
                comp_down,
                size=decoder_feat.shape[2:],
                mode='bilinear',
                align_corners=True
            )

        fused = torch.cat([comp_down, decoder_feat], dim=1)
        return self.fusion(fused)


# ============================================================================
# SECTION 5  Backbone: MultiScalePyramidExtractor
# ============================================================================

class MultiScalePyramidExtractor(nn.Module):
    """
    Shared multi-scale feature pyramid backbone.

    Extracts hierarchical feature representations at four spatial scales
    through a stem followed by four residual stages with progressive
    spatial downsampling:

        stem   : Conv_{7×7,s=2} – Conv_{3×3} – Conv_{3×3}
                 X ∈ ℝ^{B×3×H×W} → F_2 ∈ ℝ^{B×128×H/2×W/2}

        stage1 : 3 × ResidualBlock(128, 128, stride=1)
                 F_2 → F_2  ∈ ℝ^{B×128×H/2×W/2}

        stage2 : ResidualBlock(128, 256, stride=2) + 3 × ResidualBlock(256, 256)
                 F_2 → F_4  ∈ ℝ^{B×256×H/4×W/4}

        stage3 : ResidualBlock(256, 512, stride=2) + 5 × ResidualBlock(512, 512)
                 F_4 → F_8  ∈ ℝ^{B×512×H/8×W/8}

        stage4 : ResidualBlock(512, 1024, stride=2) + 2 × ResidualBlock(1024, 1024)
                 F_8 → F_16 ∈ ℝ^{B×1024×H/16×W/16}

    All weights are trained from scratch; no pre-trained initialisation
    is employed.

    Args:
        in_channels (int): Number of input image channels. Default: 3.

    Returns:
        Tuple[Tensor, Tensor, Tensor, Tensor]:
            F_2  ∈ ℝ^{B×128 ×H/2 ×W/2 },
            F_4  ∈ ℝ^{B×256 ×H/4 ×W/4 },
            F_8  ∈ ℝ^{B×512 ×H/8 ×W/8 },
            F_16 ∈ ℝ^{B×1024×H/16×W/16}.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, 64,  7, 2, 3),
            ConvBNReLU(64,          64,  3, 1, 1),
            ConvBNReLU(64,          128, 3, 1, 1)
        )

        self.stage1 = nn.Sequential(
            ResidualBlock(128, 128, 1),
            ResidualBlock(128, 128, 1),
            ResidualBlock(128, 128, 1)
        )

        self.stage2 = nn.Sequential(
            ResidualBlock(128, 256, 2),
            ResidualBlock(256, 256, 1),
            ResidualBlock(256, 256, 1),
            ResidualBlock(256, 256, 1)
        )

        self.stage3 = nn.Sequential(
            ResidualBlock(256, 512, 2),
            ResidualBlock(512, 512, 1),
            ResidualBlock(512, 512, 1),
            ResidualBlock(512, 512, 1),
            ResidualBlock(512, 512, 1),
            ResidualBlock(512, 512, 1)
        )

        self.stage4 = nn.Sequential(
            ResidualBlock(512,  1024, 2),
            ResidualBlock(1024, 1024, 1),
            ResidualBlock(1024, 1024, 1)
        )

    def forward(self, x: torch.Tensor):
        x      = self.stem(x)
        feat2  = self.stage1(x)
        feat4  = self.stage2(feat2)
        feat8  = self.stage3(feat4)
        feat16 = self.stage4(feat8)
        return feat2, feat4, feat8, feat16


# ============================================================================
# SECTION 6  RaceAwareEncoder
# ============================================================================

class RaceAwareEncoder(nn.Module):
    """
    Race-discriminative global feature encoder.

    Processes the input image X ∈ ℝ^{B×3×H×W} through a lightweight
    four-stage convolutional encoder followed by global average pooling
    to produce a compact race descriptor:

        conv stack : X → z ∈ ℝ^{B×512}  (via 4 × ConvBNReLU, stride=2 each)
        z = GlobalAvgPool( conv4( conv3( conv2( conv1(X) ) ) ) )

    Two prediction heads are derived from z:

        Race logits:
            l_r = W_2 · dropout( ReLU( W_1 · z ) )  ∈ ℝ^{B×R}

        Race embedding (continuous):
            e_r = W_4 · ReLU( W_3 · softmax(l_r) )  ∈ ℝ^{B×512}

    The race embedding e_r is broadcast over spatial dimensions and
    projected to each pyramid scale within ``M2PHFE.forward`` before
    being passed to ``HierarchicalGatedFusion``.

    Args:
        in_channels (int): Number of input channels. Default: 3.
        num_races   (int): Number of racial categories R. Default: 5.

    Returns:
        Tuple[Tensor, Tensor, Tensor]:
            l_r ∈ ℝ^{B×R}   — raw race classification logits,
            p_r ∈ ℝ^{B×R}   — race probability distribution (softmax of l_r),
            e_r ∈ ℝ^{B×512} — continuous race embedding vector.
    """

    def __init__(self, in_channels: int = 3, num_races: int = 5):
        super().__init__()

        self.conv1 = ConvBNReLU(in_channels, 64,  7, 2, 3)
        self.conv2 = ConvBNReLU(64,          128, 3, 2, 1)
        self.conv3 = ConvBNReLU(128,         256, 3, 2, 1)
        self.conv4 = ConvBNReLU(256,         512, 3, 2, 1)

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.race_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_races)
        )

        self.race_embedding = nn.Sequential(
            nn.Linear(num_races, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512)
        )

    def forward(self, x: torch.Tensor):
        x           = self.conv1(x)
        x           = self.conv2(x)
        x           = self.conv3(x)
        x           = self.conv4(x)

        race_feat   = self.global_pool(x).flatten(1)
        race_logits = self.race_classifier(race_feat)
        race_probs  = F.softmax(race_logits, dim=1)
        race_embed  = self.race_embedding(race_probs)

        return race_logits, race_probs, race_embed


# ============================================================================
# SECTION 7  MultiScaleComponentEncoder
# ============================================================================

class MultiScaleComponentEncoder(nn.Module):
    """
    Parallel multi-kernel encoder for fine-grained facial component detail.

    Processes the input image X ∈ ℝ^{B×3×H×W} through three parallel
    depthwise-separable convolutional branches, each operating at a
    distinct receptive field size:

        φ_1(X) = DWSConv_{3×3}( ConvBNReLU_{3×3}(X) )  ∈ ℝ^{B×64×H×W}
        φ_2(X) = DWSConv_{5×5}( ConvBNReLU_{5×5}(X) )  ∈ ℝ^{B×64×H×W}
        φ_3(X) = DWSConv_{7×7}( ConvBNReLU_{7×7}(X) )  ∈ ℝ^{B×64×H×W}

    The three branch outputs are concatenated along the channel axis and
    projected to a 128-channel representation via a 1×1 convolution:

        F_comp = ConvBNReLU_{1×1}( [φ_1(X); φ_2(X); φ_3(X)] )
                 ∈ ℝ^{B×128×H×W}

    The three kernel scales capture complementary structural cues:
        3×3 — fine edges (lip boundaries, eyelid lines),
        5×5 — medium texture (eyebrow shape, iris detail),
        7×7 — broader component contours (ear outline, nose profile).

    F_comp is subsequently fused into the decoder at H/2 resolution via
    ``MultiPathSkipFusion``.

    Args:
        in_channels (int): Number of input channels. Default: 3.

    Returns:
        Tensor: F_comp ∈ ℝ^{B×128×H×W}.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.scale1 = nn.Sequential(
            ConvBNReLU(in_channels, 32, 3, 1, 1),
            DepthwiseSeparableConv(32, 64, 3, 1, 1)
        )

        self.scale2 = nn.Sequential(
            ConvBNReLU(in_channels, 32, 5, 1, 2),
            DepthwiseSeparableConv(32, 64, 5, 1, 2)
        )

        self.scale3 = nn.Sequential(
            ConvBNReLU(in_channels, 32, 7, 1, 3),
            DepthwiseSeparableConv(32, 64, 7, 1, 3)
        )

        self.fusion = ConvBNReLU(192, 128, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat1 = self.scale1(x)
        feat2 = self.scale2(x)
        feat3 = self.scale3(x)
        feat  = torch.cat([feat1, feat2, feat3], dim=1)
        feat  = self.fusion(feat)
        return feat


# ============================================================================
# SECTION 8  HierarchicalGatedFusion
# ============================================================================

class HierarchicalGatedFusion(nn.Module):
    """
    Gated hierarchical fusion of race embedding and pyramid features.

    Given a spatially broadcast race feature map
    T_r ∈ ℝ^{B×C_r×H'×W'} and a backbone pyramid feature map
    T_p ∈ ℝ^{B×C_p×H'×W'} at a common spatial scale, the module
    computes a gate-weighted sum followed by adaptive dual-path attention:

        Step 1 — Independent projection to a common channel width C_out:
            V_r = ReLU( BN( Conv_{1×1}(T_r) ) )  ∈ ℝ^{B×C_out×H'×W'}
            V_p = ReLU( BN( Conv_{1×1}(T_p) ) )  ∈ ℝ^{B×C_out×H'×W'}

        Step 2 — Learnable per-stream sigmoid gates:
            G_r = σ( Conv_{1×1}(V_r) )  ∈ ℝ^{B×C_out×H'×W'}
            G_p = σ( Conv_{1×1}(V_p) )  ∈ ℝ^{B×C_out×H'×W'}

        Step 3 — Gated fusion:
            F = V_r ⊙ G_r + V_p ⊙ G_p  ∈ ℝ^{B×C_out×H'×W'}

        Step 4 — Race-conditioned attention refinement:
            F = DualPathAttentionModule(F, p_r)

        Step 5 — Two-stage convolutional refinement:
            F_out = ConvBNReLU( ConvBNReLU(F) )  ∈ ℝ^{B×C_out×H'×W'}

    This module is instantiated at four pyramid scales (H/16, H/8, H/4, H/2)
    within ``M2PHFE``, producing hierarchically fused feature maps that
    encode both global race identity and local structural information.

    Args:
        race_channels (int): Channel count C_r of the race feature map.
        comp_channels (int): Channel count C_p of the pyramid feature map.
        out_channels  (int): Output channel count C_out.
        num_races     (int): Race distribution dimensionality R. Default: 5.

    Args (forward):
        race_feat  (Tensor): T_r ∈ ℝ^{B×C_r×H'×W'}.
        comp_feat  (Tensor): T_p ∈ ℝ^{B×C_p×H'×W'}.
        race_probs (Tensor): p_r ∈ ℝ^{B×R}, or None.

    Returns:
        Tensor: F_out ∈ ℝ^{B×C_out×H'×W'}.
    """

    def __init__(self, race_channels: int, comp_channels: int,
                 out_channels: int, num_races: int = 5):
        super().__init__()

        self.race_proj = nn.Sequential(
            nn.Conv2d(race_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.comp_proj = nn.Sequential(
            nn.Conv2d(comp_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.race_gate = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )

        self.comp_gate = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )

        self.fusion_attn = DualPathAttentionModule(out_channels, num_races)

        self.refine = nn.Sequential(
            ConvBNReLU(out_channels, out_channels, 3, 1, 1),
            ConvBNReLU(out_channels, out_channels, 3, 1, 1)
        )

    def forward(self, race_feat: torch.Tensor,
                comp_feat: torch.Tensor,
                race_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        race_feat = self.race_proj(race_feat)
        comp_feat = self.comp_proj(comp_feat)

        race_g = self.race_gate(race_feat)
        comp_g = self.comp_gate(comp_feat)

        fused  = race_feat * race_g + comp_feat * comp_g
        fused  = self.fusion_attn(fused, race_probs)
        out    = self.refine(fused)

        return out


# ============================================================================
# SECTION 9  ProgressiveSegDecoder
# ============================================================================

class ProgressiveSegDecoder(nn.Module):
    """
    Progressive segmentation decoder with four bilinear upsampling stages.

    Reconstructs full-resolution segmentation logits from the hierarchically
    fused feature maps produced by ``M2PHFE``. At each stage, the decoder
    feature map is bilinearly upsampled, concatenated with the corresponding
    skip-connected fusion feature, and refined by a ``RaceGuidedDecoderBlock``.
    After the final upsampling stage, the fine-grained component feature map
    from ``MultiScaleComponentEncoder`` is integrated via ``MultiPathSkipFusion``
    before the per-pixel classification head.

    Decoder flow (spatial resolution ↑, channel depth ↓):

        F_16 ∈ ℝ^{B×512 ×H/16×W/16}
        → RaceGuidedDecoderBlock₁  → ℝ^{B×512×H/16}
        → bilinear ↑ + cat(F_8)    → ℝ^{B×768×H/8}
        → RaceGuidedDecoderBlock₂  → ℝ^{B×256×H/8}
        → bilinear ↑ + cat(F_4)    → ℝ^{B×384×H/4}
        → RaceGuidedDecoderBlock₃  → ℝ^{B×128×H/4}
        → bilinear ↑ + cat(F_2)    → ℝ^{B×192×H/2}
        → RaceGuidedDecoderBlock₄  → ℝ^{B×64 ×H/2}
        → MultiPathSkipFusion       → ℝ^{B×64 ×H/2}
        → classification head       → ℝ^{B×C×H/2}

    The final output is bilinearly upsampled to full resolution H×W within
    ``M2PHFE.forward``.

    Args:
        in_channels_list (List[int]): Channel counts [C_2, C_4, C_8, C_16].
        out_channels     (int):       Intermediate channel count. Default: 64.
        num_classes      (int):       Number of segmentation classes C.
        num_races        (int):       Race distribution dimensionality R.

    Args (forward):
        features   (List[Tensor]): [F_2, F_4, F_8, F_16] from fusion.
        comp_feat  (Tensor):       F_comp ∈ ℝ^{B×128×H×W} from component encoder.
        race_probs (Tensor):       p_r ∈ ℝ^{B×R}, or None.

    Returns:
        Tensor: Segmentation logits ∈ ℝ^{B×C×H/2×W/2}.
    """

    def __init__(self, in_channels_list: List[int], out_channels: int,
                 num_classes: int, num_races: int = 5):
        super().__init__()

        self.up1 = RaceGuidedDecoderBlock(in_channels_list[3],         512, num_races)
        self.up2 = RaceGuidedDecoderBlock(512 + in_channels_list[2],   256, num_races)
        self.up3 = RaceGuidedDecoderBlock(256 + in_channels_list[1],   128, num_races)
        self.up4 = RaceGuidedDecoderBlock(128 + in_channels_list[0],    64, num_races)

        self.comp_skip_fusion = MultiPathSkipFusion(
            comp_channels=128,
            decoder_channels=64,
            out_channels=64
        )

        self.final_conv = nn.Sequential(
            ConvBNReLU(64, 64, 3, 1, 1),
            ConvBNReLU(64, 64, 3, 1, 1),
            nn.Conv2d(64, num_classes, 1)
        )

    def forward(self, features: List[torch.Tensor],
                comp_feat: torch.Tensor,
                race_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat2, feat4, feat8, feat16 = features

        x = self.up1(feat16, race_probs)
        x = F.interpolate(x, size=feat8.shape[2:],
                          mode='bilinear', align_corners=True)
        x = torch.cat([x, feat8], dim=1)

        x = self.up2(x, race_probs)
        x = F.interpolate(x, size=feat4.shape[2:],
                          mode='bilinear', align_corners=True)
        x = torch.cat([x, feat4], dim=1)

        x = self.up3(x, race_probs)
        x = F.interpolate(x, size=feat2.shape[2:],
                          mode='bilinear', align_corners=True)
        x = torch.cat([x, feat2], dim=1)

        x = self.up4(x, race_probs)
        x = self.comp_skip_fusion(comp_feat, x)

        out = self.final_conv(x)
        return out


# ============================================================================
# SECTION 10  M2PHFE: Full Architecture
# ============================================================================

class M2PHFE(nn.Module):
    """
    M2PHFE: Multi-scale Multi-Pathway Hierarchical Feature Extraction
    for Race-Aware Facial Component Parsing.

    M2PHFE addresses the task of dense semantic segmentation of facial
    components under racial diversity by jointly modelling race identity
    and component structure through three concurrent pathways:

    Pathway 1 — Multi-scale pyramid (``MultiScalePyramidExtractor``):
        Produces hierarchical feature maps at four scales
        (H/2, H/4, H/8, H/16) capturing progressively abstract semantic
        information from coarse structure to fine texture.

    Pathway 2a — Race-aware encoding (``RaceAwareEncoder``):
        Derives a race probability distribution p_r ∈ ℝ^{B×R} and a
        continuous race embedding e_r ∈ ℝ^{B×512} from the input image.

    Pathway 2b — Multi-scale component encoding (``MultiScaleComponentEncoder``):
        Captures fine-grained facial component detail at full resolution
        using parallel 3×3, 5×5, and 7×7 depthwise-separable branches,
        producing F_comp ∈ ℝ^{B×128×H×W}.

    Hierarchical fusion (``HierarchicalGatedFusion`` × 4):
        The race embedding e_r is projected and spatially broadcast to
        each pyramid scale. At each scale the race signal and pyramid
        features are combined via a learned gating mechanism:

            F̃_s = HierarchicalGatedFusion( e_r^{(s)}, F_s, p_r ),
                  s ∈ {16, 8, 4, 2}

    Progressive decoding (``ProgressiveSegDecoder``):
        Race-conditioned upsampling recovers full-resolution predictions
        from the fused multi-scale representations.  F_comp is integrated
        at the H/2 scale via ``MultiPathSkipFusion``.

    Deep supervision:
        Auxiliary prediction heads at 1/16 and 1/8 scales supply
        additional gradient signal during training.

    Network outputs:
        seg         ∈ ℝ^{B×C×H×W}  — main segmentation logits
        aux16       ∈ ℝ^{B×C×H×W}  — deep supervision at 1/16
        aux8        ∈ ℝ^{B×C×H×W}  — deep supervision at 1/8
        race_logits ∈ ℝ^{B×R}       — race classification logits
        race_probs  ∈ ℝ^{B×R}       — race probability distribution

    Args:
        num_classes  (int): Total number of segmentation classes C.
                            Default: 55.  Set to 56 to include background.
        num_races    (int): Number of racial categories R. Default: 5.
        in_channels  (int): Number of input image channels. Default: 3.
    """

    def __init__(self, num_classes: int = 55, num_races: int = 5,
                 in_channels: int = 3):
        super().__init__()

        self.num_classes = num_classes
        self.num_races   = num_races

        self.pyramid           = MultiScalePyramidExtractor(in_channels)
        self.race_encoder      = RaceAwareEncoder(in_channels, num_races)
        self.component_encoder = MultiScaleComponentEncoder(in_channels)

        self.race_proj16 = nn.Sequential(
            nn.Linear(512, 1024), nn.ReLU(inplace=True)
        )
        self.race_proj8  = nn.Sequential(
            nn.Linear(512, 512),  nn.ReLU(inplace=True)
        )
        self.race_proj4  = nn.Sequential(
            nn.Linear(512, 256),  nn.ReLU(inplace=True)
        )
        self.race_proj2  = nn.Sequential(
            nn.Linear(512, 128),  nn.ReLU(inplace=True)
        )

        self.fusion16 = HierarchicalGatedFusion(1024, 1024, 512, num_races)
        self.fusion8  = HierarchicalGatedFusion(512,  512,  256, num_races)
        self.fusion4  = HierarchicalGatedFusion(256,  256,  128, num_races)
        self.fusion2  = HierarchicalGatedFusion(128,  128,   64, num_races)

        self.decoder = ProgressiveSegDecoder(
            in_channels_list=[64, 128, 256, 512],
            out_channels=64,
            num_classes=num_classes,
            num_races=num_races
        )

        self.aux_head16 = nn.Conv2d(512, num_classes, 1)
        self.aux_head8  = nn.Conv2d(256, num_classes, 1)

    def forward(self, x: torch.Tensor) -> dict:
        B, _, H, W = x.shape

        feat2, feat4, feat8, feat16 = self.pyramid(x)

        race_logits, race_probs, race_embed = self.race_encoder(x)

        comp_feat = self.component_encoder(x)

        race_feat16 = (self.race_proj16(race_embed)
                       .unsqueeze(-1).unsqueeze(-1)
                       .expand(-1, -1, feat16.shape[2], feat16.shape[3]))
        fused16 = self.fusion16(race_feat16, feat16, race_probs)

        race_feat8  = (self.race_proj8(race_embed)
                       .unsqueeze(-1).unsqueeze(-1)
                       .expand(-1, -1, feat8.shape[2], feat8.shape[3]))
        fused8  = self.fusion8(race_feat8,  feat8,  race_probs)

        race_feat4  = (self.race_proj4(race_embed)
                       .unsqueeze(-1).unsqueeze(-1)
                       .expand(-1, -1, feat4.shape[2], feat4.shape[3]))
        fused4  = self.fusion4(race_feat4,  feat4,  race_probs)

        race_feat2  = (self.race_proj2(race_embed)
                       .unsqueeze(-1).unsqueeze(-1)
                       .expand(-1, -1, feat2.shape[2], feat2.shape[3]))
        fused2  = self.fusion2(race_feat2,  feat2,  race_probs)

        seg_out = self.decoder(
            features=[fused2, fused4, fused8, fused16],
            comp_feat=comp_feat,
            race_probs=race_probs
        )
        seg_out = F.interpolate(seg_out, size=(H, W),
                                mode='bilinear', align_corners=True)

        aux_out16 = F.interpolate(
            self.aux_head16(fused16), size=(H, W),
            mode='bilinear', align_corners=True
        )
        aux_out8  = F.interpolate(
            self.aux_head8(fused8),   size=(H, W),
            mode='bilinear', align_corners=True
        )

        return {
            'seg':         seg_out,
            'aux16':       aux_out16,
            'aux8':        aux_out8,
            'race_logits': race_logits,
            'race_probs':  race_probs
        }

    def predict(self, x: torch.Tensor):
        """
        Inference-time forward pass returning discrete class predictions.

        Args:
            x (Tensor): Input image batch ∈ ℝ^{B×3×H×W}.

        Returns:
            Tuple[Tensor, Tensor]:
                seg_pred  ∈ ℤ^{B×H×W} — per-pixel class labels,
                race_pred ∈ ℤ^{B}      — predicted race category per image.
        """
        self.eval()
        with torch.no_grad():
            outputs   = self.forward(x)
            seg_pred  = torch.argmax(outputs['seg'],         dim=1)
            race_pred = torch.argmax(outputs['race_logits'], dim=1)
            return seg_pred, race_pred


# ============================================================================
# SECTION 11  Factory Function
# ============================================================================

def build_m2phfe(num_classes: int = 55, num_races: int = 5) -> M2PHFE:
    """
    Instantiate M2PHFE with default hyperparameters.

    Args:
        num_classes (int): Total segmentation classes C.
                           Pass 56 to include an explicit background class.
        num_races   (int): Number of racial categories R. Default: 5.

    Returns:
        M2PHFE: Initialised M2PHFE model ready for training or inference.
    """
    return M2PHFE(num_classes=num_classes, num_races=num_races)


# ============================================================================
# SECTION 12  Verification
# ============================================================================

if __name__ == '__main__':
    import sys

    print("=" * 70)
    print("  M2PHFE Architecture Verification")
    print("  Multi-scale Multi-Pathway Hierarchical Feature Extraction")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")

    model = M2PHFE(num_classes=56, num_races=5).to(device)
    x     = torch.randn(2, 3, 512, 512).to(device)

    print("\n  Running forward pass...")
    outputs = model(x)

    print(f"\n  Output shapes:")
    print(f"    input       : {list(x.shape)}")
    print(f"    seg         : {list(outputs['seg'].shape)}")
    print(f"    aux16       : {list(outputs['aux16'].shape)}")
    print(f"    aux8        : {list(outputs['aux8'].shape)}")
    print(f"    race_logits : {list(outputs['race_logits'].shape)}")
    print(f"    race_probs  : {list(outputs['race_probs'].shape)}")

    print("\n  Running backward pass...")
    loss = (outputs['seg'].mean()         +
            outputs['aux16'].mean()       +
            outputs['aux8'].mean()        +
            outputs['race_logits'].mean())
    loss.backward()

    print("\n  Pathway 2a — race modulation gradients (DualPathAttentionModule):")
    all_pass = True
    for stage_name, block in [('up1', model.decoder.up1),
                               ('up2', model.decoder.up2),
                               ('up3', model.decoder.up3),
                               ('up4', model.decoder.up4)]:
        params     = list(block.attn.race_modulation.parameters())
        grad_ok    = all(p.grad is not None         for p in params)
        nonzero_ok = all(p.grad.abs().sum() > 0     for p in params)
        status     = "PASS" if (grad_ok and nonzero_ok) else "FAIL"
        print(f"    {stage_name}.attn.race_modulation  grad:{grad_ok}  "
              f"non-zero:{nonzero_ok}  [{status}]")
        if not (grad_ok and nonzero_ok):
            all_pass = False

    print("\n  Pathway 2b — MultiScaleComponentEncoder gradients:")
    comp_branches = {
        'scale1': model.component_encoder.scale1,
        'scale2': model.component_encoder.scale2,
        'scale3': model.component_encoder.scale3,
        'fusion': model.component_encoder.fusion,
    }
    for branch_name, branch in comp_branches.items():
        params     = list(branch.parameters())
        grad_ok    = all(p.grad is not None     for p in params)
        nonzero_ok = all(p.grad.abs().sum() > 0 for p in params)
        status     = "PASS" if (grad_ok and nonzero_ok) else "FAIL"
        print(f"    component_encoder.{branch_name:6s}  grad:{grad_ok}  "
              f"non-zero:{nonzero_ok}  [{status}]")
        if not (grad_ok and nonzero_ok):
            all_pass = False

    print("\n  MultiPathSkipFusion gradients:")
    for sub_name in ['comp_downsample', 'fusion']:
        sub    = getattr(model.decoder.comp_skip_fusion, sub_name)
        params = list(sub.parameters())
        grad_ok    = all(p.grad is not None     for p in params)
        nonzero_ok = all(p.grad.abs().sum() > 0 for p in params)
        status     = "PASS" if (grad_ok and nonzero_ok) else "FAIL"
        print(f"    comp_skip_fusion.{sub_name:16s}  grad:{grad_ok}  "
              f"non-zero:{nonzero_ok}  [{status}]")
        if not (grad_ok and nonzero_ok):
            all_pass = False

    total       = sum(p.numel() for p in model.parameters())
    comp_total  = sum(p.numel() for p in model.component_encoder.parameters())
    skip_total  = sum(p.numel() for p in model.decoder.comp_skip_fusion.parameters())
    race_mod    = sum(
        sum(p.numel() for p in getattr(model.decoder, f'up{i}').attn.race_modulation.parameters())
        for i in range(1, 5)
    )

    print(f"\n  Parameter counts:")
    print(f"    Total                                : {total:>12,}")
    print(f"    MultiScaleComponentEncoder           : {comp_total:>12,}")
    print(f"    MultiPathSkipFusion                  : {skip_total:>12,}")
    print(f"    DualPathAttentionModule.race_mod × 4 : {race_mod:>12,}")

    print(f"\n{'='*70}")
    if all_pass:
        print("  ALL VERIFICATION CHECKS PASSED")
        print("  Race modulation active at all 4 decoder scales.")
        print("  MultiScaleComponentEncoder fused into ProgressiveSegDecoder.")
    else:
        print("  SOME CHECKS FAILED — review output above")
        sys.exit(1)
    print(f"{'='*70}\n")
