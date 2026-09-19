"""
Mechanically extracted V76 HGT model/runtime core.

SOURCE
------
/home/user50101/jh/results/data/eval_wrsg_sources/eval_wrsg_processed/v76_step5s_c_clean_masked_runtime_single_seed/step5s_c_clean_masked_runtime_hgt_trainer.py

SOURCE SHA256
-------------
d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8

IMPORTANT
---------
This file is generated directly from the frozen historical trainer via AST
dependency closure. It is intentionally not a conceptual reimplementation.
The purpose of this stage is exact checkpoint/runtime equivalence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
import torch
import os as _step5sc_os
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", "128"))


HGT_LAYERS = int(os.environ.get("HGT_LAYERS", "2"))


MLP_LAYERS = int(os.environ.get("MLP_LAYERS", "2"))


DROPOUT = float(os.environ.get("DROPOUT", "0.20"))


DROP_SUSPICIOUS_NODE_KEYS = os.environ.get("DROP_SUSPICIOUS_NODE_KEYS", "true").lower() in {"1", "true", "yes", "y"}


ADD_REVERSE_EDGES = os.environ.get("ADD_REVERSE_EDGES", "true").lower() in {"1", "true", "yes", "y"}


ADD_SELF_LOOPS_AS_SELF_LINEAR = os.environ.get("ADD_SELF_LOOPS_AS_SELF_LINEAR", "true").lower() in {"1", "true", "yes", "y"}


SUSPICIOUS_SUBSTRINGS = [
    "accepted", "incorrect", "buggy", "fixed", "mutated", "reference_solution",
    "wrong_answer", "hidden_failure", "failure_type", "correctness", "robustness",
    "label", "band", "dataset", "pair_source", "candidate_role", "reference_role",
    "role",
]


def sanitize_name(x: Any) -> str:
    s = str(x)
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    if not s:
        s = "empty"
    if s[0].isdigit():
        s = "_" + s
    if len(s) > 80:
        h = hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:10]
        s = s[:60] + "_" + h
    return s


def suspicious_key(k: str) -> bool:
    kl = str(k).lower()
    return any(s in kl for s in SUSPICIOUS_SUBSTRINGS)


def as_tensor(x: Any) -> Optional[torch.Tensor]:
    try:
        t = x if torch.is_tensor(x) else torch.tensor(x)
        t = t.detach().cpu().float()
        if t.numel() == 0:
            return None
        if t.dim() == 1:
            t = t.view(1, -1)
        if t.dim() > 2:
            t = t.view(t.shape[0], -1)
        return t
    except Exception:
        return None


def as_edge_index(x: Any) -> Optional[torch.Tensor]:
    try:
        t = x if torch.is_tensor(x) else torch.tensor(x)
        t = t.detach().cpu().long()
        if t.numel() == 0:
            return torch.zeros(2, 0, dtype=torch.long)
        if t.dim() != 2:
            return None
        if t.shape[0] == 2:
            return t
        if t.shape[1] == 2:
            return t.t().contiguous()
        return None
    except Exception:
        return None


def parse_edge_key(k: Any) -> Tuple[str, str, str]:
    if isinstance(k, (tuple, list)) and len(k) == 3:
        return str(k[0]), str(k[1]), str(k[2])
    s = str(k)
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 3:
            return str(parts[0]), "|".join(parts[1:-1]), str(parts[-1])
    if "__" in s:
        parts = s.split("__")
        if len(parts) >= 3:
            return str(parts[0]), "__".join(parts[1:-1]), str(parts[-1])
    # Unknown edge key. Keep it but it will likely be skipped if src/dst node types do not exist.
    return "unknown_src", sanitize_name(s), "unknown_dst"


def edge_key_to_str(et: Tuple[str, str, str]) -> str:
    return f"{et[0]}|{et[1]}|{et[2]}"


def reverse_edge_type(et: Tuple[str, str, str]) -> Tuple[str, str, str]:
    return et[2], f"rev_{et[1]}", et[0]


def edge_module_name(et: Tuple[str, str, str]) -> str:
    return sanitize_name(edge_key_to_str(et))


class GraphSpec:
    def __init__(self, graphs: List[Dict[str, Any]]):
        node_dims: Dict[str, int] = {}
        dropped_nodes = set()
        edge_types = set()

        for g in graphs:
            nf = g.get("node_features", {})
            if isinstance(nf, dict):
                for k, v in nf.items():
                    nt = str(k)
                    if DROP_SUSPICIOUS_NODE_KEYS and suspicious_key(nt):
                        dropped_nodes.add(nt)
                        continue
                    t = as_tensor(v)
                    if t is not None:
                        node_dims[nt] = max(node_dims.get(nt, 0), int(t.shape[-1]))

            ei = g.get("edge_index", {})
            if isinstance(ei, dict):
                for k, v in ei.items():
                    et = parse_edge_key(k)
                    t = as_edge_index(v)
                    if t is None:
                        continue
                    edge_types.add(et)
                    if ADD_REVERSE_EDGES:
                        edge_types.add(reverse_edge_type(et))

        self.node_types = sorted(node_dims.keys())
        self.node_dims = node_dims
        self.edge_types = sorted(edge_types, key=edge_key_to_str)
        self.edge_to_name = {edge_key_to_str(et): edge_module_name(et) for et in self.edge_types}
        self.dropped_suspicious_node_keys = sorted(dropped_nodes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_types": self.node_types,
            "node_dims": self.node_dims,
            "edge_types": [edge_key_to_str(et) for et in self.edge_types],
            "num_edge_types": len(self.edge_types),
            "edge_to_name": self.edge_to_name,
            "dropped_suspicious_node_keys": self.dropped_suspicious_node_keys,
        }


class HGTLayer(nn.Module):
    def __init__(self, spec: GraphSpec, hidden_dim: int, dropout: float):
        super().__init__()
        self.spec = spec
        self.hidden_dim = hidden_dim

        self.self_lin = nn.ModuleDict({
            sanitize_name(nt): nn.Linear(hidden_dim, hidden_dim)
            for nt in spec.node_types
        })

        self.edge_lin = nn.ModuleDict({
            edge_module_name(et): nn.Linear(hidden_dim, hidden_dim)
            for et in spec.edge_types
        })

        self.norm = nn.ModuleDict({
            sanitize_name(nt): nn.LayerNorm(hidden_dim)
            for nt in spec.node_types
        })

        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Dict[str, torch.Tensor], edge_index: Dict[Tuple[str, str, str], torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device

        new_h: Dict[str, torch.Tensor] = {}
        msg_sum: Dict[str, torch.Tensor] = {}
        msg_deg: Dict[str, torch.Tensor] = {}

        for nt in self.spec.node_types:
            x = h.get(nt)
            if x is None or x.numel() == 0:
                new_h[nt] = torch.zeros(0, self.hidden_dim, device=device)
                msg_sum[nt] = torch.zeros(0, self.hidden_dim, device=device)
                msg_deg[nt] = torch.zeros(0, 1, device=device)
            else:
                if ADD_SELF_LOOPS_AS_SELF_LINEAR:
                    base = self.self_lin[sanitize_name(nt)](x)
                else:
                    base = x
                new_h[nt] = base
                msg_sum[nt] = torch.zeros_like(base)
                msg_deg[nt] = torch.zeros(x.shape[0], 1, device=device)

        for et, ei_cpu in edge_index.items():
            src, rel, dst = et
            if src not in h or dst not in h:
                continue
            if src not in self.spec.node_types or dst not in self.spec.node_types:
                continue

            hs = h[src]
            hd = h[dst]
            if hs.numel() == 0 or hd.numel() == 0:
                continue

            ei = ei_cpu.to(device)
            if ei.numel() == 0 or ei.shape[0] != 2:
                continue

            src_idx = ei[0]
            dst_idx = ei[1]
            valid = (src_idx >= 0) & (src_idx < hs.shape[0]) & (dst_idx >= 0) & (dst_idx < hd.shape[0])
            if valid.sum().item() == 0:
                continue
            src_idx = src_idx[valid]
            dst_idx = dst_idx[valid]

            e_name = edge_module_name(et)
            if e_name not in self.edge_lin:
                continue

            msg = self.edge_lin[e_name](hs.index_select(0, src_idx))
            msg_sum[dst].index_add_(0, dst_idx, msg)
            msg_deg[dst].index_add_(0, dst_idx, torch.ones(msg.shape[0], 1, device=device))

        out: Dict[str, torch.Tensor] = {}
        for nt in self.spec.node_types:
            x = new_h[nt]
            if x.numel() == 0:
                out[nt] = x
                continue
            deg = msg_deg[nt].clamp_min(1.0)
            x = x + msg_sum[nt] / deg
            x = self.norm[sanitize_name(nt)](x)
            x = F.gelu(x)
            x = self.dropout(x)
            out[nt] = x

        return out


class HGTPairContrastEncoder(nn.Module):
    def __init__(self, spec: GraphSpec, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.spec = spec
        self.hidden_dim = hidden_dim

        self.node_proj = nn.ModuleDict({
            sanitize_name(nt): nn.Linear(spec.node_dims[nt], hidden_dim)
            for nt in spec.node_types
        })

        self.node_type_embed = nn.ParameterDict({
            sanitize_name(nt): nn.Parameter(torch.zeros(hidden_dim))
            for nt in spec.node_types
        })

        self.layers = nn.ModuleList([
            HGTLayer(spec, hidden_dim, dropout)
            for _ in range(max(1, layers))
        ])

        # mean + max readout per type, plus safe numeric features.
        self.readout_dim = len(spec.node_types) * hidden_dim * 2 + 7

    def encode_graph(self, graph: Dict[str, Any]) -> torch.Tensor:
        device = next(self.parameters()).device
        node_features: Dict[str, torch.Tensor] = graph["node_features"]
        edge_index: Dict[Tuple[str, str, str], torch.Tensor] = graph["edge_index"]

        h: Dict[str, torch.Tensor] = {}
        for nt in self.spec.node_types:
            x = node_features.get(nt)
            if x is None or x.numel() == 0:
                h[nt] = torch.zeros(0, self.hidden_dim, device=device)
            else:
                x = x.to(device)
                z = self.node_proj[sanitize_name(nt)](x)
                z = z + self.node_type_embed[sanitize_name(nt)].view(1, -1)
                h[nt] = F.gelu(z)

        for layer in self.layers:
            h = layer(h, edge_index)

        parts = []
        for nt in self.spec.node_types:
            z = h.get(nt)
            if z is None or z.numel() == 0:
                parts.append(torch.zeros(self.hidden_dim * 2, device=device))
            else:
                mean = z.mean(dim=0)
                mx = z.max(dim=0).values
                parts.append(torch.cat([mean, mx], dim=0))

        num = graph["numeric_features"].to(device).float()
        parts.append(num)

        return torch.cat(parts, dim=0)

    def forward_batch_embeddings(self, batch: List[Dict[str, Any]]) -> torch.Tensor:
        return torch.stack([self.encode_graph(g) for g in batch], dim=0)


class HGTClassifier(nn.Module):
    def __init__(self, spec: GraphSpec):
        super().__init__()
        self.encoder = HGTPairContrastEncoder(spec, HIDDEN_DIM, HGT_LAYERS, DROPOUT)

        mlp: List[nn.Module] = [nn.LayerNorm(self.encoder.readout_dim)]
        d = self.encoder.readout_dim
        for _ in range(max(1, MLP_LAYERS)):
            mlp += [nn.Linear(d, HIDDEN_DIM), nn.GELU(), nn.Dropout(DROPOUT)]
            d = HIDDEN_DIM
        self.mlp = nn.Sequential(*mlp)
        self.binary = nn.Linear(HIDDEN_DIM, 2)
        self.robustness = nn.Linear(HIDDEN_DIM, 3)

    def forward(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        emb = self.encoder.forward_batch_embeddings(batch)
        h = self.mlp(emb)
        return {
            "binary_logits": self.binary(h),
            "robustness_logits": self.robustness(h),
            "embedding": h,
        }
