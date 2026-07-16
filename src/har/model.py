"""ST-GCN (Yan et al., AAAI 2018) for skeleton-based action recognition."""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block_graph import BlockSpatialGraphConv
from .ctr_graph import CTRSpatialGraphConv


SPATIAL_OPERATORS = (
    "stgcn",
    "ctr_static",
    "ctr_dynamic",
    "block_plain",
    "block_spd",
)

def load_class_families(data_dir):
    data_dir = Path(data_dir)
    classes = json.load(open(data_dir / "classes.json"))
    groups_path = data_dir / "verb_groups.json"
    if not groups_path.exists():
        raise FileNotFoundError(f"missing verb_groups.json at {groups_path}")
    groups = json.load(open(groups_path))
    label_to_id = {cls["label"]: i for i, cls in enumerate(classes)}
    families, covered = [], set()
    for group_labels in groups.values():
        ids = [label_to_id[label] for label in group_labels if label in label_to_id]
        if not ids:
            continue
        dup = sorted(i for i in ids if i in covered)
        if dup:
            raise ValueError(f"classes appear in multiple verb families: {dup}")
        families.append(ids)
        covered.update(ids)
    families.extend([[i] for i in range(len(classes)) if i not in covered])
    return families


class SpatialGraphConv(nn.Module):
    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(in_ch, out_ch * k, kernel_size=1)

    def forward(self, x, A):
        # x: (N, C, T, V), A: (K, V, V)
        N, _, T, V = x.shape
        x = self.conv(x).view(N, self.k, -1, T, V)
        return torch.einsum("nkctv,kvw->nctw", x, A)


class STGCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride=1, t_kernel=9, dropout=0.5,
                 residual=True, spatial_operator="stgcn", num_joints=None,
                 physical_adjacency=None):
        super().__init__()
        pad = (t_kernel - 1) // 2
        if spatial_operator not in SPATIAL_OPERATORS:
            raise ValueError(f"unknown spatial operator: {spatial_operator}")
        self.spatial_operator = spatial_operator
        if spatial_operator == "stgcn":
            self.gcn = SpatialGraphConv(in_ch, out_ch, k)
        elif spatial_operator.startswith("ctr_"):
            if num_joints is None:
                raise ValueError("CTR spatial operators require num_joints")
            self.gcn = CTRSpatialGraphConv(
                in_ch,
                out_ch,
                k,
                num_joints,
                dynamic=spatial_operator == "ctr_dynamic",
            )
        else:
            if physical_adjacency is None:
                raise ValueError("Block spatial operators require physical_adjacency")
            self.gcn = BlockSpatialGraphConv(
                in_ch,
                out_ch,
                torch.as_tensor(physical_adjacency),
                use_spd=spatial_operator == "block_spd",
            )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.tcn = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, (t_kernel, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(out_ch),
            nn.Dropout(dropout),
        )
        if not residual:
            self.residual = None
        elif in_ch == out_ch and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, (stride, 1)), nn.BatchNorm2d(out_ch)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x) if self.residual is not None else 0
        if self.spatial_operator.startswith("block_"):
            x = self.gcn(x)
        else:
            x = self.gcn(x, A)
        x = self.tcn(self.bn1(x))
        return self.relu(x + res)


class STGCN(nn.Module):
    def __init__(self, num_classes, A, in_channels=3, dropout=0.5, edge_importance=True,
                 progress_head=False, rgb_dim=0, duration_dim=0, families=None,
                 adaptive_graph=False, spatial_operator="stgcn"):
        super().__init__()
        if spatial_operator not in SPATIAL_OPERATORS:
            raise ValueError(f"unknown spatial operator: {spatial_operator}")
        if adaptive_graph and spatial_operator != "stgcn":
            raise ValueError("alternative spatial operators cannot use adaptive_graph")
        self.spatial_operator = spatial_operator
        self.register_buffer("A", torch.tensor(A))
        # Phase 13 candidate 2: learned global additive offset on the adjacency
        # stack (AGCN-style), zero-init so training starts from the fixed graph.
        self.A_offset = nn.Parameter(torch.zeros(A.shape)) if adaptive_graph else None
        self.progress_head = progress_head
        self.rgb_dim = rgb_dim
        self.duration_dim = duration_dim
        if rgb_dim and progress_head:
            raise ValueError("rgb fusion + progress head not supported together")
        if families is not None and not rgb_dim:
            raise ValueError("factorized head requires rgb fusion")
        if duration_dim and not rgb_dim:
            raise ValueError("duration feature requires rgb fusion")
        k, V, _ = A.shape
        self.data_bn = nn.BatchNorm1d(in_channels * V)
        cfg = [
            (in_channels, 64, 1, False),
            (64, 64, 1, True),
            (64, 64, 1, True),
            (64, 64, 1, True),
            (64, 128, 2, True),
            (128, 128, 1, True),
            (128, 128, 1, True),
            (128, 256, 2, True),
            (256, 256, 1, True),
            (256, 256, 1, True),
        ]
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(
                    i,
                    o,
                    k,
                    stride=s,
                    dropout=dropout,
                    residual=r,
                    spatial_operator=spatial_operator,
                    num_joints=V,
                    physical_adjacency=A,
                )
                for i, o, s, r in cfg
            ]
        )
        if edge_importance and spatial_operator == "stgcn":
            self.edge_imp = nn.ParameterList(
                [nn.Parameter(torch.ones(A.shape)) for _ in self.blocks]
            )
        else:
            # Alternative operators own their learned topology inside each
            # block. Stacking external edge importance would introduce a
            # second, non-identifiable topology parameterization.
            self.edge_imp = [1.0] * len(self.blocks)
        # Late fusion (Phase 3): frozen RGB hand-crop embedding projected to 256
        # and concatenated with the pooled skeleton feature before the classifier.
        if rgb_dim:
            self.rgb_proj = nn.Sequential(
                nn.BatchNorm1d(rgb_dim),
                nn.Linear(rgb_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            fused_dim = 512 + duration_dim
            if families is None:
                self.fusion_fc = nn.Linear(fused_dim, num_classes)
            else:
                self._validate_families(num_classes, families)
                fam_of = torch.empty(num_classes, dtype=torch.long)
                family_mask = torch.zeros(len(families), num_classes, dtype=torch.bool)
                for fam_idx, ids in enumerate(families):
                    fam_of[ids] = fam_idx
                    family_mask[fam_idx, ids] = True
                self.register_buffer("fam_of", fam_of)
                self.register_buffer("family_mask", family_mask)
                self.family_fc = nn.Linear(fused_dim, len(families))
                self.object_fc = nn.Linear(fused_dim, num_classes)
        else:
            self.fc = nn.Conv2d(256, num_classes, kernel_size=1)
        if self.progress_head:
            self.progress_conv = nn.Conv1d(256, 1, kernel_size=1)

    @staticmethod
    def _validate_families(num_classes, families):
        seen = set()
        for fam in families:
            if not fam:
                raise ValueError("families must not contain empty groups")
            for class_id in fam:
                if not 0 <= class_id < num_classes:
                    raise ValueError(f"class id out of range in families: {class_id}")
                if class_id in seen:
                    raise ValueError(f"class id appears in multiple families: {class_id}")
                seen.add(class_id)
        missing = sorted(set(range(num_classes)) - seen)
        if missing:
            raise ValueError(f"families do not cover all classes: {missing}")

    def _features(self, x):
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).reshape(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
        A = self.A if self.A_offset is None else self.A + self.A_offset
        for block, imp in zip(self.blocks, self.edge_imp):
            x = block(x, A * imp)
        return x

    def forward(self, x, rgb=None, dur=None):
        # x: (N, C, T, V); rgb: (N, rgb_dim) frozen embedding when rgb_dim > 0;
        # dur: (N, duration_dim) z-scored segment duration when duration_dim > 0
        x = self._features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        if self.rgb_dim:
            z = self.rgb_proj(rgb)
            parts = [x.view(x.shape[0], -1), z]
            if self.duration_dim:
                parts.append(dur)
            fused = torch.cat(parts, dim=1)
            if hasattr(self, "family_fc"):
                family_logits = self.family_fc(fused)
                object_scores = self.object_fc(fused)
                family_log_probs = F.log_softmax(family_logits, dim=1)
                masked_scores = object_scores.unsqueeze(1).masked_fill(
                    ~self.family_mask.unsqueeze(0), float("-inf")
                )
                family_object_norm = torch.logsumexp(masked_scores, dim=2)
                # These are already log-probabilities, so CrossEntropyLoss/log_softmax
                # and argmax keep working without changing train/eval code.
                return family_log_probs[:, self.fam_of] + (
                    object_scores - family_object_norm[:, self.fam_of]
                )
            return self.fusion_fc(fused)
        return self.fc(x).view(x.shape[0], -1)

    def extract_features(self, x):
        """Pooled 256-d features before the classifier (for t-SNE etc.)."""
        x = self._features(x)
        return torch.nn.functional.adaptive_avg_pool2d(x, 1).view(x.shape[0], -1)

    def forward_endpoint_with_features(self, x):
        """Return skeleton-only endpoint logits and their shared pooled features."""

        if self.rgb_dim or self.progress_head:
            raise RuntimeError(
                "endpoint feature sharing requires a skeleton-only classifier"
            )
        features = self.extract_features(x)
        logits = self.fc(features[:, :, None, None]).view(features.shape[0], -1)
        return logits, features

    def extract_temporal_features(self, x):
        """Joint-pooled temporal features in oldest-to-newest order (N, T, 256)."""
        x = self._features(x)
        return x.mean(dim=3).transpose(1, 2).contiguous()

    def forward_progress(self, x):
        if not self.progress_head:
            raise RuntimeError("progress head is disabled")
        T = x.shape[2]
        x = self._features(x)
        logits = self.fc(torch.nn.functional.adaptive_avg_pool2d(x, 1)).view(x.shape[0], -1)
        prog = x.mean(dim=3)
        prog = torch.sigmoid(self.progress_conv(prog))
        prog = F.interpolate(prog, size=T, mode="linear", align_corners=True).squeeze(1)
        return logits, prog
