"""Compact masked-motion pretraining primitives for 45-frame HAR windows.

This is an independent implementation of the MAMP equations adapted to the
registered InHARD streaming window.  The raw view is kept unchanged so the
workspace axes remain available; the second view removes the hip translation
at every frame to expose body-relative motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


NUM_FRAMES = 45
NUM_JOINTS = 21
HIP_INDEX = 0
RAW_CHANNELS = 3
VIEW_CHANNELS = 6
TEMPORAL_PATCH_SIZE = 3
TEMPORAL_TOKEN_COUNT = NUM_FRAMES // TEMPORAL_PATCH_SIZE
TOKEN_COUNT = TEMPORAL_TOKEN_COUNT * NUM_JOINTS
PATCH_DIM = VIEW_CHANNELS * TEMPORAL_PATCH_SIZE
MASK_RATIO = 0.9
MASK_TEMPERATURE = 0.8
MOTION_TARGET_EPS = 1e-6
VISIBLE_TOKEN_COUNT = int(TOKEN_COUNT * (1.0 - MASK_RATIO))
MASKED_TOKEN_COUNT = TOKEN_COUNT - VISIBLE_TOKEN_COUNT


def mamp_model_contract() -> dict:
    """Return the frozen, JSON-serializable behavior contract for Checkpoint F."""

    return {
        "artifact_version": 1,
        "input": {
            "frames": NUM_FRAMES,
            "joints": NUM_JOINTS,
            "hip_index": HIP_INDEX,
            "raw_channels": RAW_CHANNELS,
            "view_channels": VIEW_CHANNELS,
            "views": ["raw_identity", "per_frame_hip_centered"],
        },
        "patching": {
            "temporal_patch_size": TEMPORAL_PATCH_SIZE,
            "temporal_tokens": TEMPORAL_TOKEN_COUNT,
            "token_count": TOKEN_COUNT,
            "patch_dim": PATCH_DIM,
        },
        "masking": {
            "algorithm": "cpu_gumbel_motion_topk",
            "ratio": MASK_RATIO,
            "temperature": MASK_TEMPERATURE,
            "visible_tokens": VISIBLE_TOKEN_COUNT,
            "masked_tokens": MASKED_TOKEN_COUNT,
        },
        "target": {
            "motion": "backward_delta_first_frame_zero",
            "normalization": "per_patch_mean_variance",
            "epsilon": MOTION_TARGET_EPS,
            "loss": "masked_patch_mse",
        },
        "encoder": {
            "width": 192,
            "depth": 4,
            "heads": 6,
            "mlp_width": 768,
            "dropout": 0.0,
        },
        "decoder": {
            "width": 128,
            "depth": 2,
            "heads": 4,
            "mlp_width": 512,
            "dropout": 0.0,
        },
        "endpoint_feature_dim": 256,
    }


def _validate_windows(windows: torch.Tensor) -> None:
    if not isinstance(windows, torch.Tensor):
        raise TypeError("windows must be a torch.Tensor")
    expected = (RAW_CHANNELS, NUM_FRAMES, NUM_JOINTS)
    if windows.ndim != 4 or tuple(windows.shape[1:]) != expected:
        raise ValueError(f"windows must have shape (N,{','.join(map(str, expected))})")
    if not windows.dtype.is_floating_point:
        raise ValueError("windows must use a floating-point dtype")
    if len(windows) == 0:
        raise ValueError("windows must not be empty")
    if not torch.isfinite(windows).all():
        raise ValueError("windows contain NaN or infinity")


def _validate_hip_index(hip_index: int) -> None:
    if not isinstance(hip_index, int) or not 0 <= hip_index < NUM_JOINTS:
        raise ValueError(f"hip_index must be in [0,{NUM_JOINTS})")


def build_dual_view(
    windows: torch.Tensor, hip_index: int = HIP_INDEX
) -> torch.Tensor:
    """Return unchanged raw coordinates beside per-frame hip-centered pose."""

    _validate_windows(windows)
    _validate_hip_index(hip_index)
    body = windows - windows[..., hip_index : hip_index + 1]
    return torch.cat((windows, body), dim=1)


def fit_dual_view_normalization(
    windows: torch.Tensor,
    fit_indices,
    hip_index: int = HIP_INDEX,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit six channel statistics using only explicit fit-fold row indices."""

    _validate_windows(windows)
    _validate_hip_index(hip_index)
    if not isinstance(eps, (float, int)) or eps <= 0:
        raise ValueError("eps must be positive")
    indices = torch.as_tensor(fit_indices, device=windows.device)
    if indices.ndim != 1 or indices.numel() == 0:
        raise ValueError("fit_indices must be a non-empty one-dimensional array")
    if indices.dtype == torch.bool or indices.dtype.is_floating_point:
        raise ValueError("fit_indices must contain integers")
    indices = indices.to(torch.long)
    if int(indices.min()) < 0 or int(indices.max()) >= len(windows):
        raise ValueError("fit_indices contain an out-of-range row")
    if torch.unique(indices).numel() != indices.numel():
        raise ValueError("fit_indices must not contain duplicate rows")

    fit_views = build_dual_view(windows.index_select(0, indices), hip_index)
    stable = fit_views.to(torch.float64)
    mean = stable.mean(dim=(0, 2, 3))
    std = stable.std(dim=(0, 2, 3), correction=0).clamp_min(float(eps))
    return mean.to(windows.dtype), std.to(windows.dtype)


def _validated_statistics(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.as_tensor(mean, device=device, dtype=dtype)
    std = torch.as_tensor(std, device=device, dtype=dtype)
    if mean.shape != (VIEW_CHANNELS,) or std.shape != (VIEW_CHANNELS,):
        raise ValueError(f"mean and std must each have shape ({VIEW_CHANNELS},)")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("normalization statistics contain NaN or infinity")
    if torch.any(std <= 0):
        raise ValueError("normalization standard deviations must be positive")
    return mean, std


def normalize_dual_view(
    windows: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    hip_index: int = HIP_INDEX,
) -> torch.Tensor:
    """Build and normalize both views without changing their coordinate axes."""

    views = build_dual_view(windows, hip_index)
    mean, std = _validated_statistics(
        mean, std, device=views.device, dtype=views.dtype
    )
    return (views - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def _motion_patches(normalized_views: torch.Tensor) -> torch.Tensor:
    if (
        normalized_views.ndim != 4
        or tuple(normalized_views.shape[1:])
        != (VIEW_CHANNELS, NUM_FRAMES, NUM_JOINTS)
        or not normalized_views.dtype.is_floating_point
    ):
        raise ValueError(
            "normalized_views must have shape "
            f"(N,{VIEW_CHANNELS},{NUM_FRAMES},{NUM_JOINTS})"
        )
    if len(normalized_views) == 0 or not torch.isfinite(normalized_views).all():
        raise ValueError("normalized_views must be non-empty and finite")
    motion = torch.zeros_like(normalized_views)
    motion[:, :, 1:] = normalized_views[:, :, 1:] - normalized_views[:, :, :-1]
    patches = motion.reshape(
        len(motion), VIEW_CHANNELS, TEMPORAL_TOKEN_COUNT,
        TEMPORAL_PATCH_SIZE, NUM_JOINTS,
    )
    return (
        patches.permute(0, 2, 4, 3, 1)
        .contiguous()
        .view(len(motion), TOKEN_COUNT, PATCH_DIM)
    )


def normalized_motion_targets(
    normalized_views: torch.Tensor, eps: float = MOTION_TARGET_EPS
) -> torch.Tensor:
    """Return backward-motion targets normalized independently per patch."""

    if not isinstance(eps, (float, int)) or eps <= 0:
        raise ValueError("eps must be positive")
    target = _motion_patches(normalized_views)
    mean = target.mean(dim=-1, keepdim=True)
    variance = target.var(dim=-1, correction=0, keepdim=True)
    return (target - mean) / torch.sqrt(variance + float(eps))


@dataclass(frozen=True)
class MaskingPlan:
    """A reproducible MAE permutation and its corresponding binary mask."""

    mask: torch.Tensor
    ids_keep: torch.Tensor
    ids_restore: torch.Tensor

    def __post_init__(self) -> None:
        if self.mask.ndim != 2 or self.mask.shape[1] != TOKEN_COUNT:
            raise ValueError(f"mask must have shape (N,{TOKEN_COUNT})")
        batch = self.mask.shape[0]
        if batch == 0:
            raise ValueError("masking plan must not be empty")
        if self.mask.dtype != torch.bool:
            raise ValueError("mask must use bool dtype")
        if self.ids_keep.shape != (batch, VISIBLE_TOKEN_COUNT):
            raise ValueError(
                f"ids_keep must have shape (N,{VISIBLE_TOKEN_COUNT})"
            )
        if self.ids_restore.shape != (batch, TOKEN_COUNT):
            raise ValueError(f"ids_restore must have shape (N,{TOKEN_COUNT})")
        if self.ids_keep.dtype != torch.long or self.ids_restore.dtype != torch.long:
            raise ValueError("mask indices must use torch.long dtype")
        devices = {self.mask.device, self.ids_keep.device, self.ids_restore.device}
        if len(devices) != 1:
            raise ValueError("mask tensors must be on the same device")
        if not torch.all(self.mask.sum(dim=1) == MASKED_TOKEN_COUNT):
            raise ValueError(
                f"each mask must contain exactly {MASKED_TOKEN_COUNT} tokens"
            )
        if (
            torch.any(self.ids_keep < 0)
            or torch.any(self.ids_keep >= TOKEN_COUNT)
            or torch.any(self.ids_restore < 0)
            or torch.any(self.ids_restore >= TOKEN_COUNT)
        ):
            raise ValueError("mask indices contain an out-of-range token")
        expected = torch.arange(TOKEN_COUNT, device=self.mask.device).expand(batch, -1)
        if not torch.equal(torch.sort(self.ids_restore, dim=1).values, expected):
            raise ValueError("ids_restore must contain one permutation per row")
        ids_shuffle = torch.argsort(self.ids_restore, dim=1)
        if not torch.equal(ids_shuffle[:, :VISIBLE_TOKEN_COUNT], self.ids_keep):
            raise ValueError("ids_keep does not match the restoration permutation")
        shuffled_mask = torch.ones_like(ids_shuffle, dtype=torch.bool)
        shuffled_mask[:, :VISIBLE_TOKEN_COUNT] = False
        expected_mask = torch.gather(shuffled_mask, 1, self.ids_restore)
        if not torch.equal(self.mask, expected_mask):
            raise ValueError("mask does not match the restoration permutation")

    def to(self, device) -> "MaskingPlan":
        return MaskingPlan(
            self.mask.to(device),
            self.ids_keep.to(device),
            self.ids_restore.to(device),
        )


def sample_motion_aware_mask(
    normalized_views: torch.Tensor,
    generator: torch.Generator,
    mask_ratio: float = MASK_RATIO,
    tau: float = MASK_TEMPERATURE,
) -> MaskingPlan:
    """Sample high-motion tokens with CPU Gumbel top-k ranking.

    Keeping mask sampling on CPU gives training scripts an exact generator
    state to checkpoint, independent of the accelerator RNG implementation.
    """

    if normalized_views.device.type != "cpu":
        raise ValueError("motion-aware mask sampling requires CPU views")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("generator must be a CPU torch.Generator")
    if mask_ratio != MASK_RATIO:
        raise ValueError(f"registered MAMP mask_ratio must be {MASK_RATIO}")
    if not isinstance(tau, (float, int)) or tau <= 0:
        raise ValueError("tau must be positive")

    patches = _motion_patches(normalized_views)
    intensity = patches.abs().sum(dim=-1)
    log_probability = torch.log_softmax(intensity / float(tau), dim=1)
    uniform = torch.rand(
        log_probability.shape,
        dtype=log_probability.dtype,
        device="cpu",
        generator=generator,
    )
    limit = torch.finfo(uniform.dtype).eps
    uniform = uniform.clamp(min=limit, max=1.0 - limit)
    gumbel = -torch.log(-torch.log(uniform))
    # Low scores are visible; the largest motion-guided scores are masked.
    ids_shuffle = torch.argsort(log_probability + gumbel, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :VISIBLE_TOKEN_COUNT]
    shuffled_mask = torch.ones_like(ids_shuffle, dtype=torch.bool)
    shuffled_mask[:, :VISIBLE_TOKEN_COUNT] = False
    mask = torch.gather(shuffled_mask, 1, ids_restore)
    return MaskingPlan(mask, ids_keep, ids_restore)


def masked_reconstruction_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean squared error over masked patches only."""

    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must have the same (N,L,D) shape")
    if prediction.shape[1:] != (TOKEN_COUNT, PATCH_DIM):
        raise ValueError(
            f"prediction must have shape (N,{TOKEN_COUNT},{PATCH_DIM})"
        )
    if not prediction.dtype.is_floating_point or not target.dtype.is_floating_point:
        raise ValueError("prediction and target must be floating-point tensors")
    if mask.shape != prediction.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("mask must be bool with shape (N,L)")
    if mask.device != prediction.device or target.device != prediction.device:
        raise ValueError("prediction, target, and mask must share a device")
    if not torch.any(mask):
        raise ValueError("mask must select at least one patch")
    per_patch = (prediction - target).square().mean(dim=-1)
    return per_patch.masked_select(mask).mean()


def _initialize_transformer(module: nn.Module) -> None:
    for current in module.modules():
        if isinstance(current, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(current.weight)
            if current.bias is not None:
                nn.init.zeros_(current.bias)
        elif isinstance(current, nn.LayerNorm):
            nn.init.ones_(current.weight)
            nn.init.zeros_(current.bias)
    # MultiheadAttention's packed projection is a raw Parameter, not Linear.
    for current in module.modules():
        if isinstance(current, nn.MultiheadAttention):
            nn.init.xavier_uniform_(current.in_proj_weight)
            if current.in_proj_bias is not None:
                nn.init.zeros_(current.in_proj_bias)


class MAMPEncoder(nn.Module):
    """Four-layer encoder shared by pretraining and endpoint classification."""

    embedding_dim = 192

    def __init__(
        self,
        view_mean: torch.Tensor,
        view_std: torch.Tensor,
        *,
        depth: int = 4,
        num_heads: int = 6,
        mlp_dim: int = 768,
        dropout: float = 0.0,
    ):
        super().__init__()
        if (depth, num_heads, mlp_dim) != (4, 6, 768):
            raise ValueError("registered MAMP encoder must use depth=4, heads=6, mlp=768")
        if not isinstance(dropout, (float, int)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        mean, std = _validated_statistics(
            view_mean, view_std, device=torch.device("cpu"), dtype=torch.float32
        )
        self.register_buffer("view_mean", mean.clone())
        self.register_buffer("view_std", std.clone())
        self.patch_embedding = nn.Conv2d(
            VIEW_CHANNELS,
            self.embedding_dim,
            kernel_size=(TEMPORAL_PATCH_SIZE, 1),
            stride=(TEMPORAL_PATCH_SIZE, 1),
        )
        self.temporal_embedding = nn.Parameter(
            torch.empty(1, TEMPORAL_TOKEN_COUNT, 1, self.embedding_dim)
        )
        self.joint_embedding = nn.Parameter(
            torch.empty(1, 1, NUM_JOINTS, self.embedding_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            norm=nn.LayerNorm(self.embedding_dim),
            enable_nested_tensor=False,
        )
        _initialize_transformer(self)
        nn.init.trunc_normal_(self.temporal_embedding, std=0.02)
        nn.init.trunc_normal_(self.joint_embedding, std=0.02)

    def normalize(self, windows: torch.Tensor) -> torch.Tensor:
        return normalize_dual_view(windows, self.view_mean, self.view_std)

    def _embedded_tokens(self, windows: torch.Tensor) -> torch.Tensor:
        views = self.normalize(windows)
        tokens = self.patch_embedding(views).permute(0, 2, 3, 1)
        expected = (
            len(windows), TEMPORAL_TOKEN_COUNT, NUM_JOINTS, self.embedding_dim
        )
        if tuple(tokens.shape) != expected:
            raise RuntimeError(f"unexpected patch embedding shape {tuple(tokens.shape)}")
        tokens = tokens + self.temporal_embedding + self.joint_embedding
        return tokens.reshape(len(windows), TOKEN_COUNT, self.embedding_dim)

    def forward(
        self, windows: torch.Tensor, ids_keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self._embedded_tokens(windows)
        if ids_keep is not None:
            expected = (len(windows), VISIBLE_TOKEN_COUNT)
            if ids_keep.shape != expected or ids_keep.dtype != torch.long:
                raise ValueError(f"ids_keep must have shape {expected} and long dtype")
            if ids_keep.device != tokens.device:
                raise ValueError("ids_keep and windows must share a device")
            if torch.any(ids_keep < 0) or torch.any(ids_keep >= TOKEN_COUNT):
                raise ValueError("ids_keep contains an out-of-range token")
            tokens = torch.gather(
                tokens,
                1,
                ids_keep.unsqueeze(-1).expand(-1, -1, self.embedding_dim),
            )
        return self.transformer(tokens)

    def encode_full(self, windows: torch.Tensor) -> torch.Tensor:
        return self(windows)


class MAMPPretrainer(nn.Module):
    """Asymmetric decoder that predicts normalized motion at masked tokens."""

    decoder_dim = 128

    def __init__(self, encoder: MAMPEncoder):
        super().__init__()
        if not isinstance(encoder, MAMPEncoder):
            raise TypeError("encoder must be a MAMPEncoder")
        self.encoder = encoder
        self.decoder_projection = nn.Linear(encoder.embedding_dim, self.decoder_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, self.decoder_dim))
        self.decoder_temporal_embedding = nn.Parameter(
            torch.empty(1, TEMPORAL_TOKEN_COUNT, 1, self.decoder_dim)
        )
        self.decoder_joint_embedding = nn.Parameter(
            torch.empty(1, 1, NUM_JOINTS, self.decoder_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.decoder_dim,
            nhead=4,
            dim_feedforward=512,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            layer,
            num_layers=2,
            norm=nn.LayerNorm(self.decoder_dim),
            enable_nested_tensor=False,
        )
        self.motion_head = nn.Linear(self.decoder_dim, PATCH_DIM)
        _initialize_transformer(self.decoder_projection)
        _initialize_transformer(self.decoder)
        _initialize_transformer(self.motion_head)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_temporal_embedding, std=0.02)
        nn.init.trunc_normal_(self.decoder_joint_embedding, std=0.02)

    def forward(
        self, windows: torch.Tensor, masking: MaskingPlan
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(masking, MaskingPlan):
            raise TypeError("masking must be a MaskingPlan")
        if masking.mask.device != windows.device:
            raise ValueError("masking plan and windows must share a device")
        if masking.mask.shape[0] != len(windows):
            raise ValueError("masking plan and windows have different batch sizes")

        visible = self.decoder_projection(
            self.encoder(windows, masking.ids_keep)
        )
        mask_tokens = self.mask_token.expand(
            len(windows), MASKED_TOKEN_COUNT, self.decoder_dim
        )
        shuffled = torch.cat((visible, mask_tokens), dim=1)
        decoded = torch.gather(
            shuffled,
            1,
            masking.ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim),
        )
        decoded = decoded.view(
            len(windows), TEMPORAL_TOKEN_COUNT, NUM_JOINTS, self.decoder_dim
        )
        decoded = (
            decoded
            + self.decoder_temporal_embedding
            + self.decoder_joint_embedding
        ).view(len(windows), TOKEN_COUNT, self.decoder_dim)
        prediction = self.motion_head(self.decoder(decoded))
        target = normalized_motion_targets(self.encoder.normalize(windows))
        loss = masked_reconstruction_loss(prediction, target, masking.mask)
        return loss, prediction, target


class MAMPClassifier(nn.Module):
    """Endpoint classifier with a 256-dimensional downstream feature contract."""

    feature_dim = 256

    def __init__(self, encoder: MAMPEncoder, num_classes: int = 14):
        super().__init__()
        if not isinstance(encoder, MAMPEncoder):
            raise TypeError("encoder must be a MAMPEncoder")
        if not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.encoder = encoder
        self.feature_norm = nn.LayerNorm(encoder.embedding_dim)
        self.feature_projection = nn.Linear(encoder.embedding_dim, self.feature_dim)
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        _initialize_transformer(self.feature_norm)
        _initialize_transformer(self.feature_projection)
        _initialize_transformer(self.classifier)

    def extract_features(self, windows: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder.encode_full(windows).mean(dim=1)
        return self.feature_projection(self.feature_norm(pooled))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(windows))
