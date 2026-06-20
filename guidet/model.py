"""TinyGUIDetector: strip-conv backbone + dense heads (stride 4).

Why it can be tiny (see docs/DESIGN.md):
* Corners are local, scale-free features -> no extent regression, no FPN of
  detection heads, single stride-4 output.
* Strip (1xk / kx1 depthwise) convolutions propagate context along rows and
  columns - the convolutional analogue of axial attention.
* A pooled global context gate covers theme-level signals (dark mode etc.).

Width/depth presets live in ``ARCHS`` (verified in out/analysis/
scale_check.json; the beat-YOLO mandate budget is 1,286,140 total params =
half of YOLO26n). ``C_1.25M`` is the param-saturating default; ``w1`` is the
original 190K-class configuration (note: checkpoints from before the bex/mx
head addition do not load into any current config - the head shapes changed).

Input: float images in [0, 1], shape (B, 3, H, W) with H, W % 16 == 0.
Output dict:
* ``logits``: (B, 6, H/4, W/4)  - [tl, br, eh, ev, m, mx] (pre-sigmoid)
* ``off``:    (B, 4, H/4, W/4)  - sub-cell corner offsets, in (0, 1.5)
* ``bex``:    (B, 4, H/4, W/4)  - blob-extent offsets, in (-0.75, 0.75)
* ``feat``:   (B, cf, H/4, W/4) - fused features (consumed by the verifier)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_LOGITS = 6   # tl, br, eh, ev, m, mx

# name: backbone widths/depths + verifier reduce/hidden (see scale_check.json)
ARCHS = {
    "w1": dict(c4=32, c8=64, c16=96, cf=32, sm=16,
               n4=3, n8=4, n16=3, nsm=2, r=24, hidden=96),
    "A_400K": dict(c4=48, c8=88, c16=120, cf=48, sm=24,
                   n4=4, n8=4, n16=3, nsm=3, r=32, hidden=128),
    "B_750K": dict(c4=72, c8=120, c16=168, cf=72, sm=36,
                   n4=5, n8=5, n16=3, nsm=3, r=48, hidden=192),
    "C_1.25M": dict(c4=96, c8=160, c16=224, cf=96, sm=48,
                    n4=5, n8=5, n16=4, nsm=3, r=64, hidden=208),
}
# Default = the param-saturating point named by the beat-YOLO mandate
# (total with VerifierV2: 1,253,692 <= 1,286,140 = half YOLO26n).
# design_model.md §6 recommends B_750K as the headline *training* point
# (more affordable images under the FLOPs budget); both are one constructor
# arg away. w1 exists for cheap ablations only - pre-Phase-2 checkpoints do
# not load into any config (clean break: logits 5->6ch, new bex head).
DEFAULT_ARCH = "C_1.25M"


def _bn_act(c: int):
    return nn.Sequential(nn.BatchNorm2d(c), nn.SiLU(inplace=True))


class StripBlock(nn.Module):
    """Residual depthwise block: 3x3 + 1xk + kx1 (summed) -> pointwise."""

    def __init__(self, c: int, k: int = 9):
        super().__init__()
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.dwh = nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c, bias=False)
        self.dwv = nn.Conv2d(c, c, (k, 1), padding=(k // 2, 0), groups=c, bias=False)
        self.mid = _bn_act(c)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        y = self.mid(self.dw3(x) + self.dwh(x) + self.dwv(x))
        return x + self.bn(self.pw(y))


def _down(cin: int, cout: int):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.Conv2d(cin, cout, 1, bias=False),
        _bn_act(cout),
    )


class GlobalContext(nn.Module):
    """SE-style gate from a globally pooled vector (theme / dark-mode signal)."""

    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1)

    def forward(self, x):
        g = torch.sigmoid(self.fc(F.adaptive_avg_pool2d(x, 1)))
        return x * g


class TinyBackbone(nn.Module):
    def __init__(self, c4: int = 32, c8: int = 64, c16: int = 96,
                 cf: int = 32, sm: int = 16, n4: int = 3, n8: int = 4,
                 n16: int = 3, nsm: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, sm, 3, stride=2, padding=1, bias=False), _bn_act(sm),
            nn.Conv2d(sm, c4, 3, stride=2, padding=1, bias=False), _bn_act(c4),
        )
        self.s4 = nn.Sequential(*[StripBlock(c4, 9) for _ in range(n4)])
        self.d8 = _down(c4, c8)
        self.s8 = nn.Sequential(*[StripBlock(c8, 15) for _ in range(n8)])
        self.d16 = _down(c8, c16)
        self.s16 = nn.Sequential(*[StripBlock(c16, 15) for _ in range(n16)])
        self.ctx = GlobalContext(c16)
        self.lat4 = nn.Sequential(nn.Conv2d(c4, cf, 1, bias=False), nn.BatchNorm2d(cf))
        self.lat8 = nn.Sequential(nn.Conv2d(c8, cf, 1, bias=False), nn.BatchNorm2d(cf))
        self.lat16 = nn.Sequential(nn.Conv2d(c16, cf, 1, bias=False), nn.BatchNorm2d(cf))
        self.smooth = nn.Sequential(*[StripBlock(cf, 9) for _ in range(nsm)])

    def forward(self, x):
        f4 = self.s4(self.stem(x))
        f8 = self.s8(self.d8(f4))
        f16 = self.ctx(self.s16(self.d16(f8)))
        p8 = self.lat8(f8) + F.interpolate(self.lat16(f16), scale_factor=2, mode="nearest")
        p4 = self.lat4(f4) + F.interpolate(p8, scale_factor=2, mode="nearest")
        return self.smooth(p4)


class DenseHeads(nn.Module):
    def __init__(self, cf: int = 32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cf, cf, 3, padding=1, groups=cf, bias=False),
            nn.Conv2d(cf, cf, 1, bias=False), _bn_act(cf),
        )
        self.logits = nn.Conv2d(cf, N_LOGITS, 1)   # tl, br, eh, ev, m, mx
        self.off = nn.Conv2d(cf, 4, 1)
        self.bex = nn.Conv2d(cf, 4, 1)
        # Sparse-positive maps: bias the logits negative so training starts calm.
        nn.init.constant_(self.logits.bias, -4.0)

    def forward(self, f):
        b = self.body(f)
        return (self.logits(b),
                torch.sigmoid(self.off(b)) * 1.5,
                torch.sigmoid(self.bex(b)) * 1.5 - 0.75)


class TinyGUIDetector(nn.Module):
    STRIDE = 4

    def __init__(self, arch: str | dict = DEFAULT_ARCH):
        super().__init__()
        cfg = dict(ARCHS[arch]) if isinstance(arch, str) else dict(arch)
        self.arch = arch if isinstance(arch, str) else "custom"
        self.cfg = cfg
        self.backbone = TinyBackbone(cfg["c4"], cfg["c8"], cfg["c16"],
                                     cfg["cf"], cfg["sm"], cfg["n4"],
                                     cfg["n8"], cfg["n16"], cfg["nsm"])
        self.heads = DenseHeads(cfg["cf"])

    def forward(self, x):
        f = self.backbone((x - 0.5) * 2.0)
        logits, off, bex = self.heads(f)
        return dict(logits=logits, off=off, bex=bex, feat=f)

    @torch.no_grad()
    def predict_maps(self, x) -> tuple[dict, torch.Tensor]:
        """Forward + sigmoid -> numpy maps consumable by guidet.grouping,
        plus the verifier input stack cat(feat, sigmoided maps) (B, cf+6,
        h, w)."""
        out = self.forward(x)
        sg = torch.sigmoid(out["logits"])
        p = sg[0].cpu().numpy()
        maps = dict(tl=p[0], br=p[1], eh=p[2], ev=p[3], m=p[4], mx=p[5],
                    off=out["off"][0].cpu().numpy(),
                    bex=out["bex"][0].cpu().numpy())
        return maps, torch.cat([out["feat"], sg], dim=1)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
