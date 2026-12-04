"""The three architectures compared in this project: baseline ResNet, first proposed model, RamanConformer.

The model code is copied unchanged from where it was first written; only class names were
prefixed so the three models can live in one file. Class names do not appear in saved weights,
so checkpoints load the same way as before.

* Baseline: ``resnet.py`` from the Bacteria-ID repository (Ho et al., Nature Communications 2019),
  https://github.com/csho33/bacteria-ID, MIT License, Copyright (c) 2019 Chi-Sing Ho.
* First proposed model: multi-scale ResNet with squeeze-and-excitation (Experiments 3-5),
  from ``archive/experiment3_4_5_first_proposed.ipynb``.
* RamanConformer: our architecture, from section 7 of ``archive/experiment6_7_ramanconformer.ipynb``.

Use ``build(name)`` to create a model; it checks the parameter count.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

NUM_CLASSES = 30


# =====================================================================================
# Baseline: Bacteria-ID 1D ResNet (copied from resnet.py, MIT License)
# =====================================================================================
class BaselineResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BaselineResidualBlock, self).__init__()

        # Layers
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5,
            stride=stride, padding=2, dilation=1, bias=False)
        self.bn1 = nn.BatchNorm1d(num_features=out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5,
            stride=1, padding=2, dilation=1, bias=False)
        self.bn2 = nn.BatchNorm1d(num_features=out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False),
                nn.BatchNorm1d(out_channels))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class BaselineResNet(nn.Module):
    def __init__(self, hidden_sizes, num_blocks, input_dim=1000,
        in_channels=64, n_classes=30):
        super(BaselineResNet, self).__init__()
        assert len(num_blocks) == len(hidden_sizes)
        self.input_dim = input_dim
        self.in_channels = in_channels
        self.n_classes = n_classes
        
        self.conv1 = nn.Conv1d(1, self.in_channels, kernel_size=5, stride=1,
            padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(self.in_channels)
        
        # Flexible number of residual encoding layers
        layers = []
        strides = [1] + [2] * (len(hidden_sizes) - 1)
        for idx, hidden_size in enumerate(hidden_sizes):
            layers.append(self._make_layer(hidden_size, num_blocks[idx],
                stride=strides[idx]))
        self.encoder = nn.Sequential(*layers)

        self.z_dim = self._get_encoding_size()
        self.linear = nn.Linear(self.z_dim, self.n_classes)


    def encode(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.encoder(x)
        z = x.view(x.size(0), -1)
        return z

    def forward(self, x):
        z = self.encode(x)
        return self.linear(z)


    def _make_layer(self, out_channels, num_blocks, stride=1):
        strides = [stride] + [1] * (num_blocks - 1)
        blocks = []
        for stride in strides:
            blocks.append(BaselineResidualBlock(self.in_channels, out_channels,
                stride=stride))
            self.in_channels = out_channels
        return nn.Sequential(*blocks)

    def _get_encoding_size(self):
        """
        Returns the dimension of the encoded input.
        """
        temp = Variable(torch.rand(1, 1, self.input_dim))
        z = self.encode(temp)
        z_dim = z.data.size(1)
        return z_dim


# =====================================================================================
# First proposed model: multi-scale ResNet + squeeze-and-excitation (Experiments 3-5)
# =====================================================================================
class FirstProposedResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + identity)


class FirstProposedStem(nn.Module):
    def __init__(self, out_channels=64):
        super().__init__()
        def branch(kernel_size):
            return nn.Sequential(
                nn.Conv1d(1, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
            )
        self.branch_3 = branch(3)
        self.branch_7 = branch(7)
        self.branch_15 = branch(15)
        self.fuse = nn.Sequential(
            nn.Conv1d(out_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = torch.cat([self.branch_3(x), self.branch_7(x), self.branch_15(x)], dim=1)
        return self.fuse(x)


class FirstProposedSEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Conv1d(channels, reduced_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(reduced_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.excitation(self.pool(x))


class FirstProposedNet(nn.Module):
    def __init__(self, n_classes=30, dropout=0.3):
        super().__init__()
        self.stem = FirstProposedStem(out_channels=64)
        self.stage1 = nn.Sequential(FirstProposedResidualBlock(64, 64), FirstProposedResidualBlock(64, 64))
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.stage2 = nn.Sequential(FirstProposedResidualBlock(64, 128), FirstProposedResidualBlock(128, 128))
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.stage3 = nn.Sequential(FirstProposedResidualBlock(128, 192), FirstProposedResidualBlock(192, 192))
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.se = FirstProposedSEBlock(192, reduction=16)
        self.stage4 = nn.Sequential(FirstProposedResidualBlock(192, 256), FirstProposedResidualBlock(256, 256))
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.se(self.pool3(self.stage3(x)))
        x = self.stage4(x)
        x = self.global_pool(x).squeeze(-1)
        return self.classifier(x)


# =====================================================================================
# RamanConformer
# =====================================================================================
class ConformerStem(nn.Module):
    """Eq. (2): three parallel convs (k=5,11,21; 32 ch each) -> concat -> BN -> GELU."""
    def __init__(self, branch_channels=32, kernel_sizes=(5, 11, 21)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(1, branch_channels, k, padding=k // 2, bias=False) for k in kernel_sizes
        ])
        self.bn = nn.BatchNorm1d(branch_channels * len(kernel_sizes))

    def forward(self, x):                       # (B, 1, 1000) -> (B, 96, 1000)
        return F.gelu(self.bn(torch.cat([b(x) for b in self.branches], dim=1)))


class ConformerSegmentation(nn.Module):
    """Three stride-2 convs (k=5,5,3): 1000 -> 500 -> 250 -> 125 segments of d features."""
    def __init__(self, in_channels=96, d_model=128):
        super().__init__()
        layers = []
        channels = in_channels
        for k in (5, 5, 3):
            layers += [nn.Conv1d(channels, d_model, k, stride=2, padding=k // 2, bias=False),
                       nn.BatchNorm1d(d_model), nn.GELU()]
            channels = d_model
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # (B, 96, 1000) -> (B, 128, 125)
        return self.net(x)


class ConformerConvModule(nn.Module):
    """Eq. (10): pointwise conv + GLU -> depthwise conv (k=15) -> BN -> SiLU -> pointwise conv."""
    def __init__(self, d_model=128, kernel_size=15):
        super().__init__()
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)

    def forward(self, x):                       # x: (B, S, d)
        x = x.transpose(1, 2)
        x = F.glu(self.pw1(x), dim=1)
        x = F.silu(self.bn(self.dw(x)))
        return self.pw2(x).transpose(1, 2)


class RamanConformerBlock(nn.Module):
    """Eqs. (3)-(5): pre-norm MHSA -> conv module -> FFN, each with dropout + residual."""
    def __init__(self, d_model=128, n_heads=8, ffn_expansion=2, dw_kernel=15, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.conv = ConformerConvModule(d_model, dw_kernel)
        self.drop2 = nn.Dropout(dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_expansion * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_expansion * d_model, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.drop1(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.drop2(self.conv(self.ln2(x)))
        return x + self.ffn(self.ln3(x))


class ConformerAttentionPooling(nn.Module):
    """Eq. (12): one learned query attends (8 heads) over the segments."""
    def __init__(self, d_model=128, n_heads=8, attn_dropout=0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=attn_dropout, batch_first=True)

    def forward(self, z, return_weights=False):
        q = self.query.expand(z.size(0), -1, -1)
        out, weights = self.attn(q, z, z, need_weights=return_weights, average_attn_weights=True)
        return (out.squeeze(1), weights.squeeze(1)) if return_weights else out.squeeze(1)


class RamanConformer(nn.Module):
    def __init__(self, n_classes=30, d_model=128, n_heads=8, n_blocks=6,
                 ffn_expansion=2, dw_kernel=15, dropout=0.1):
        super().__init__()
        self.stem = ConformerStem()
        self.segmentation = ConformerSegmentation(96, d_model)
        self.blocks = nn.ModuleList([
            RamanConformerBlock(d_model, n_heads, ffn_expansion, dw_kernel, dropout) for _ in range(n_blocks)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.pool = ConformerAttentionPooling(d_model, n_heads, attn_dropout=dropout)
        self.head_ln = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x, return_pool_weights=False):    # x: (B, 1, 1000)
        x = self.segmentation(self.stem(x)).transpose(1, 2)   # (B, 125, 128)
        for block in self.blocks:
            x = block(x)
        z = self.final_ln(x)
        if return_pool_weights:
            pooled, weights = self.pool(z, return_weights=True)
            return self.fc(self.head_ln(pooled)), weights     # weights: (B, 125)
        return self.fc(self.head_ln(self.pool(z)))


# =====================================================================================
# RamanConformer ablations (each changes one component; the original classes are not modified)
# =====================================================================================
class NoAttentionBlock(RamanConformerBlock):
    """A1': RamanConformer block without the multi-head self-attention step (conv module + FFN only)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.ln1, self.attn, self.drop1     # removed, not just bypassed, so the parameter count is honest

    def forward(self, x):
        x = x + self.drop2(self.conv(self.ln2(x)))
        return x + self.ffn(self.ln3(x))


class RamanConformerNoAttention(RamanConformer):
    """A1': no self-attention in the six encoder blocks. Tests whether long-range attention matters."""

    def __init__(self, n_classes=30, d_model=128, n_heads=8, n_blocks=6, ffn_expansion=2, dw_kernel=15, dropout=0.1):
        super().__init__(n_classes, d_model, n_heads, n_blocks, ffn_expansion, dw_kernel, dropout)
        self.blocks = nn.ModuleList([NoAttentionBlock(d_model, n_heads, ffn_expansion, dw_kernel, dropout)
                                     for _ in range(n_blocks)])


class RamanConformerSingleScale(RamanConformer):
    """A2': the multi-scale stem (kernels 5, 11, 21) replaced by three branches with the same kernel 11.
    Same number of channels; tests whether the multi-scale view matters."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stem = ConformerStem(kernel_sizes=(11, 11, 11))


class PositionSpecificHead(nn.Module):
    """A3' head: each segment is projected to `per_segment` features, then all 125 segments are flattened
    and classified with one linear layer, so every weight is tied to a position on the wavenumber axis,
    like the baseline ResNet's flattened head (125 x 25 = 3,125 features; the baseline flattens 100 x 32 = 3,200)."""

    def __init__(self, d_model=128, n_segments=125, per_segment=25, n_classes=30):
        super().__init__()
        self.proj = nn.Linear(d_model, per_segment)
        self.fc = nn.Linear(n_segments * per_segment, n_classes)

    def forward(self, z):                       # z: (B, S, d)
        return self.fc(self.proj(z).flatten(1))


class RamanConformerFlattenHead(RamanConformer):
    """A3': attention pooling replaced by a position-specific flattened head (ablation A3).
    Tests whether the pooled, position-free head is what makes RamanConformer robust to calibration shift."""

    def __init__(self, n_classes=30, d_model=128, n_heads=8, n_blocks=6, ffn_expansion=2, dw_kernel=15, dropout=0.1):
        super().__init__(n_classes, d_model, n_heads, n_blocks, ffn_expansion, dw_kernel, dropout)
        del self.pool, self.head_ln, self.fc
        self.head = PositionSpecificHead(d_model, 125, 25, n_classes)

    def forward(self, x, return_pool_weights=False):
        if return_pool_weights:
            raise ValueError('This variant has no attention pooling.')
        x = self.segmentation(self.stem(x)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.head(self.final_ln(x))


ABLATIONS = {
    'rc_no_attention': ("A1'", 'no self-attention', RamanConformerNoAttention),
    'rc_single_scale': ("A2'", 'single-scale stem (kernel 11 x 3)', RamanConformerSingleScale),
    'rc_flatten_head': ("A3'", 'position-specific flattened head instead of attention pooling', RamanConformerFlattenHead),
}


# =====================================================================================
# Building models by name
# =====================================================================================
EXPECTED_PARAMETERS = {
    'baseline': 1_340_878,
    'first_proposed': 1_508_138,
    'ramanconformer': 1_372_670,
    'rc_no_attention': 974_846,        # A1': the removed attention layers held 29% of the parameters
    'rc_single_scale': 1_372_542,      # A2'
    'rc_flatten_head': 1_399_373,      # A3'
}


def build(name, n_classes=NUM_CLASSES):
    """Create a model by name: 'baseline', 'first_proposed', 'ramanconformer' or an ablation in ABLATIONS."""
    if name == 'baseline':
        model = BaselineResNet(hidden_sizes=[100] * 6, num_blocks=[2] * 6, input_dim=1000,
                               in_channels=64, n_classes=n_classes)
    elif name == 'first_proposed':
        model = FirstProposedNet(n_classes=n_classes, dropout=0.3)
    elif name == 'ramanconformer':
        model = RamanConformer(n_classes=n_classes, d_model=128, n_heads=8, n_blocks=6,
                               ffn_expansion=2, dw_kernel=15, dropout=0.1)
    elif name in ABLATIONS:
        model = ABLATIONS[name][2](n_classes=n_classes, d_model=128, n_heads=8, n_blocks=6,
                                   ffn_expansion=2, dw_kernel=15, dropout=0.1)
    else:
        raise ValueError(f'Unknown model {name!r}; use one of {list(EXPECTED_PARAMETERS)}')
    if n_classes == NUM_CLASSES:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert count == EXPECTED_PARAMETERS[name], f'{name}: {count:,} parameters, expected {EXPECTED_PARAMETERS[name]:,}'
    return model
