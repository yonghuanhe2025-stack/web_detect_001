from __future__ import annotations
import torch
import torch.nn as nn
from typing import List, Dict, Any

class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float=0.15):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h = self.fc1(x)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return self.norm(x + h)

class ResMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: List[int], out_dim: int=3, dropout: float=0.15):
        super().__init__()
        layers=[]
        dim = hidden[0]
        layers += [nn.Linear(input_dim, dim), nn.GELU(), nn.Dropout(dropout)]
        # residual blocks at first hidden dim
        layers += [ResBlock(dim, dropout=dropout), ResBlock(dim, dropout=dropout)]
        # projection stages
        for h in hidden[1:]:
            layers += [nn.Linear(dim, h), nn.GELU(), nn.Dropout(dropout)]
            dim = h
        layers += [nn.Linear(dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def load_model(ckpt_path: str, input_dim: int, hidden: List[int], device: str="cpu"):
    model = ResMLP(input_dim=input_dim, hidden=hidden, out_dim=3)
    sd = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd)
    model.to(device)
    model.eval()
    return model


class Chomp1d(nn.Module):
    """Remove extra padding on the right for causal conv."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.chomp1 = Chomp1d(pad)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.chomp2 = Chomp1d(pad)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.out_act = nn.GELU()

    def forward(self, x):
        h = self.conv1(x)
        h = self.chomp1(h)
        h = self.act1(h)
        h = self.drop1(h)
        h = self.conv2(h)
        h = self.chomp2(h)
        h = self.act2(h)
        h = self.drop2(h)
        res = x if self.down is None else self.down(x)
        return self.out_act(h + res)


class TCNSeq(nn.Module):
    """TCN for sequence regression.

    Input:  (B, T, F)
    Output: (B, T, 3)
    """

    def __init__(
        self,
        input_dim: int,
        channels: List[int],
        kernel_size: int = 3,
        dropout: float = 0.1,
        out_dim: int = 3,
    ):
        super().__init__()
        assert len(channels) >= 1
        layers = []
        in_ch = input_dim
        for i, out_ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    in_ch,
                    int(out_ch),
                    kernel_size=int(kernel_size),
                    dilation=int(dilation),
                    dropout=float(dropout),
                )
            )
            in_ch = int(out_ch)
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Conv1d(in_ch, out_dim, kernel_size=1)

    def forward(self, x):
        # x: (B,T,F) -> (B,F,T)
        x = x.transpose(1, 2)
        h = self.tcn(x)
        y = self.head(h)  # (B,3,T)
        return y.transpose(1, 2)  # (B,T,3)


def build_model_from_meta(meta: Dict[str, Any]) -> nn.Module:
    m = meta.get("model", {})
    mtype = str(m.get("type", "resmlp")).lower()
    if mtype in ("tcn_seq", "tcn", "tcnseq"):
        input_dim = int(m["input_dim"])
        channels = m.get("channels") or m.get("hidden") or [256, 256, 128, 128]
        kernel = int(m.get("kernel_size", 3))
        dropout = float(m.get("dropout", 0.1))
        return TCNSeq(input_dim=input_dim, channels=[int(x) for x in channels], kernel_size=kernel, dropout=dropout, out_dim=3)

    input_dim = int(m.get("input_dim", 0))
    if not input_dim:
        raise ValueError("meta.model.input_dim missing")
    hidden = [int(x) for x in (m.get("hidden") or [512, 512, 256, 128])]
    dropout = float(m.get("dropout", 0.15))
    return ResMLP(input_dim=input_dim, hidden=hidden, out_dim=3, dropout=dropout)


def load_model_by_meta(ckpt_path: str, meta: Dict[str, Any], device: str = "cpu") -> nn.Module:
    model = build_model_from_meta(meta)
    sd = torch.load(ckpt_path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        model.load_state_dict(sd["state_dict"], strict=True)
    else:
        model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model
