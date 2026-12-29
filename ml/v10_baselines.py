"""
Modern Post-Processing Baselines for BrasilCast-500 v10 (Apples-to-Apples Comparisons).

All neural baselines share the EXACT same splits, losses (`brasilcast_joint_loss`),
and `CoupledProbabilisticHeads` (anchored to 51-member IFS ENS spread with smooth
physical consistency Tmax >= Tmin + 0.5 C, Td2m <= Tmax):

  1. `Terrain2DCNNNet` (`2D-CNN-Terrain`):
       Identical 5-block FiLM trunk & probabilistic heads as `BrasilCast500NetV10`,
       replacing `BrasilNH-Diff` with a learned 2D Residual CNN (~59.5k extra params)
       operating directly on the exact same 32x32 500 m & 2 km elevation/water rasters
       plus 8 broadcast synoptic forcing channels -> (B, 12, 32, 32) -> 20-dim vector.
       ZERO analytical physics!

  2. `StationEmbeddingDRN` (`Rasp & Lerch 2018 DRN`):
       Standard 3-layer residual MLP (h=256) consuming 42 ensemble features + 10 static
       DEM features + 4 continuous log-lead features + learned `nn.Embedding(668, 16)`
       station ID embedding (index 667 = <UNK>, trained with 10% station-ID dropout;
       stations absent from the training split map cleanly to <UNK>).

  3. `SpatialGNNPostProcessor` (`Feik et al. 2024` style inductive k-NN GNN):
       2-layer inductive EdgeConv/MPNN (k=8 nearest active observed *training* stations
       per (init_date, lead) snapshot; zero transductive leak in 4-fold unseen-state CV!).
       Node features = [ens_feats(42), static_geo(10), lead_raw(4)] = 56 dims.
       Edge features = [log1p(dist_km)/5, dlat/5, dlon/5, delev/500, dwater] = 5 dims.

  4. `train_infer_gbdt_full489k` (`Full-489k Multi-Seed GBDT`):
       Zero row subsampling (100% of 489,061 training rows), multi-seed ensembling
       (default 42, 137, 2026), early stopping (`max_iter=400`, `n_iter_no_change=20`).
       Uses LightGBM (fast, exact purged val early stopping) when installed, with clean
       fallback to sklearn `HistGradientBoostingRegressor/Classifier`.
"""

from __future__ import annotations
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.brasilcast_500 import CONT_VARS, QUANTILES_9, RAIN_THRESH_5, FiLMResBlock, brasilcast_joint_loss
from ml.brasilcast_500_v10 import CoupledProbabilisticHeads
from physics.brasil_nh_diff_v10 import StationPhysicsBankV10

UNK_STATION_IDX = 667
N_STATION_EMBED = 668


# =============================================================================
# 1. 2D-CNN-TERRAIN BASELINE (EXACT SAME FiLM TRUNK, ZERO ANALYTICAL PHYSICS)
# =============================================================================
class _ResConv2dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.silu(out + self.skip(x))


class TerrainResCNN2D(nn.Module):
    """~59.5k-param 2D Residual CNN replacing BrasilNH-Diff on identical (B, 12, 32, 32) inputs."""

    OUT_DIM = 20

    def __init__(self, out_dim: int = 20):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
        )
        self.b1 = _ResConv2dBlock(24, 24, stride=2)  # 32 -> 16
        self.b2 = _ResConv2dBlock(24, 32, stride=2)  # 16 -> 8
        self.b3 = _ResConv2dBlock(32, 40, stride=2)  # 8 -> 4
        self.proj = nn.Sequential(
            nn.Linear(80, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        # x_img: (B, 12, 32, 32)
        h = self.stem(x_img)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)  # (B, 40, 4, 4)
        c_pool = h[:, :, 1:3, 1:3].mean(dim=(2, 3))
        g_pool = h.mean(dim=(2, 3))
        return self.proj(torch.cat([c_pool, g_pool], dim=-1))


class Terrain2DCNNNet(nn.Module):
    """
    `2D-CNN-Terrain` Baseline:
    Identical FiLM trunk (hidden=256, n_blocks=5) & `CoupledProbabilisticHeads` as
    `BrasilCast500NetV10`, replacing `BrasilNH-Diff` with `TerrainResCNN2D`.
    """

    def __init__(
        self,
        ens_feat_dim: int,
        static_geo_dim: int,
        regime_dim: int,
        hidden: int = 256,
        n_blocks: int = 5,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.terrain_cnn = TerrainResCNN2D(out_dim=TerrainResCNN2D.OUT_DIM)

        self.lead_proj = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16))
        self.cond_net = nn.Sequential(nn.Linear(regime_dim + 16, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        in_total = ens_feat_dim + static_geo_dim + TerrainResCNN2D.OUT_DIM + 16
        self.in_proj = nn.Sequential(nn.Linear(in_total, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(hidden, 48, dropout=dropout) for _ in range(n_blocks)])
        self.heads = CoupledProbabilisticHeads(hidden=hidden)

    def cnn_param_count(self) -> int:
        return sum(p.numel() for p in self.terrain_cnn.parameters())

    def forward(self, batch: dict[str, torch.Tensor], bank: StationPhysicsBankV10 | None = None) -> dict[str, torch.Tensor]:
        B = batch["ens_feats"].shape[0]
        if bank is not None and hasattr(bank, "h_500m"):
            si = batch["st_idx"]
            h5 = bank.h_500m[si]
            w5 = bank.water_500m[si]
            h2 = bank.h_2km[si]
            w2 = bank.water_2km[si]
        else:
            h5 = batch["h_500m"]
            w5 = batch["water_500m"]
            h2 = batch["h_2km"]
            w2 = batch["water_2km"]

        # Normalize 4 terrain rasters to O(1)
        h5_n = (h5 / 500.0).clamp(-0.5, 4.5)
        h2_n = (h2 / 500.0).clamp(-0.5, 4.5)
        w5_n = w5.clamp(0.0, 1.0)
        w2_n = w2.clamp(0.0, 1.0)

        # Compute 8 broadcast synoptic forcing channels normalized to O(1)
        t_clip = batch["t2m_syn"].clamp(-10.0, 48.0)
        td_clip = torch.minimum(batch["td2m_syn"].clamp(-20.0, 35.0), t_clip)
        es_t = 6.112 * torch.exp(17.67 * t_clip / (t_clip + 243.5))
        es_td = 6.112 * torch.exp(17.67 * td_clip / (td_clip + 243.5))
        rh = (es_td / es_t.clamp_min(1.0)).clamp(0.05, 1.0)
        dz_air = (batch["z850_syn"] - batch["z925_syn"]).clamp(250.0, 1600.0)
        gamma_env = (-(batch["t850_syn"] - batch["t925_syn"]) / dz_air).clamp(-0.004, 0.011)

        syn_8 = torch.stack([
            (batch["u_steer"] / 10.0).clamp(-4.0, 4.0),
            (batch["v_steer"] / 10.0).clamp(-4.0, 4.0),
            (batch["u10_syn"] / 6.0).clamp(-4.0, 4.0),
            (batch["v10_syn"] / 6.0).clamp(-4.0, 4.0),
            rh,
            gamma_env * 100.0,
            (batch["sw_rad"] / 250.0).clamp(0.0, 2.5),
            batch["tcc"].clamp(0.0, 1.0),
        ], dim=1).view(B, 8, 1, 1).expand(B, 8, h5.shape[1], h5.shape[2])

        x_img = torch.cat([torch.stack([h5_n, w5_n, h2_n, w2_n], dim=1), syn_8], dim=1)
        cnn_vec = self.terrain_cnn(x_img)

        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)
        lead_emb = self.lead_proj(lead_raw)

        cond = self.cond_net(torch.cat([batch["regime_feats"], lead_emb], dim=-1))
        x_in = torch.cat([batch["ens_feats"], batch["static_geo"], cnn_vec, lead_emb], dim=-1)
        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.heads(h_rain=h, h_cont=h, batch=batch, aux=None, use_phys_inject=False)


# =============================================================================
# 2. STATION-EMBEDDING DRN BASELINE (RASP & LERCH 2018 STYLE)
# =============================================================================
class _MLPResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(h)))
        x = self.drop(x)
        return h + self.fc2(x)


class StationEmbeddingDRN(nn.Module):
    """
    Rasp & Lerch (2018) Distributional Regression Network with learned station embeddings.
    Standard 3-layer residual MLP (h=256) taking:
      42 ensemble features + 10 static DEM + 4 log-lead + 16-dim nn.Embedding(668, 16).
    Index 667 is <UNK>, trained with 10% station-ID dropout.
    """

    def __init__(
        self,
        ens_feat_dim: int = 42,
        static_geo_dim: int = 10,
        n_stations: int = N_STATION_EMBED,
        emb_dim: int = 16,
        unk_idx: int = UNK_STATION_IDX,
        hidden: int = 256,
        n_blocks: int = 3,
        st_dropout: float = 0.10,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.unk_idx = unk_idx
        self.st_dropout = st_dropout
        self.st_emb = nn.Embedding(n_stations, emb_dim)
        nn.init.normal_(self.st_emb.weight, std=0.05)

        in_dim = ens_feat_dim + static_geo_dim + 4 + emb_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([_MLPResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.heads = CoupledProbabilisticHeads(hidden=hidden)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        seen_station_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        st_idx = batch["st_idx"].clamp(0, self.unk_idx)
        if seen_station_mask is not None:
            is_seen = seen_station_mask[st_idx]
            st_idx = torch.where(is_seen, st_idx, torch.full_like(st_idx, self.unk_idx))
        if self.training and self.st_dropout > 0.0:
            drop_m = torch.rand_like(st_idx.float()) < self.st_dropout
            st_idx = torch.where(drop_m, torch.full_like(st_idx, self.unk_idx), st_idx)
        e_st = self.st_emb(st_idx)

        tau_h = batch["lead_hours"].clamp(1.0, 360.0)
        ln_tau = torch.log1p(tau_h) / math.log1p(336.0)
        lin_tau = tau_h / 336.0
        lead_raw = torch.stack([ln_tau, lin_tau, torch.sin(math.pi * lin_tau), torch.cos(math.pi * lin_tau)], dim=-1)

        x_in = torch.cat([batch["ens_feats"], batch["static_geo"], lead_raw, e_st], dim=-1)
        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h)
        return self.heads(h_rain=h, h_cont=h, batch=batch, aux=None, use_phys_inject=False)


# =============================================================================
# 3. INDUCTIVE SPATIAL k-NN GNN BASELINE (FEIK ET AL. 2024 STYLE)
# =============================================================================
def build_static_station_graph(
    lats: np.ndarray,
    lons: np.ndarray,
    elevs: np.ndarray,
    wfrac_10km: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute Haversine distance matrix (S, S) in km and normalized static edge features
    (S, S, 5): [log1p(dist_km)/5.0, dlat/5.0, dlon/5.0, delev/500.0, dwater].
    Convention: edge_feat[i, j] points from neighbor j -> target i (j - i).
    """
    lat_r = np.radians(lats.astype(np.float64))
    lon_r = np.radians(lons.astype(np.float64))
    dlat_r = lat_r[None, :] - lat_r[:, None]
    dlon_r = lon_r[None, :] - lon_r[:, None]
    a = np.sin(dlat_r * 0.5) ** 2 + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon_r * 0.5) ** 2
    dist_km = (2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float32)

    dlat = np.clip((lats[None, :] - lats[:, None]) / 5.0, -5.0, 5.0).astype(np.float32)
    dlon = np.clip((lons[None, :] - lons[:, None]) / 5.0, -5.0, 5.0).astype(np.float32)
    delev = np.clip((elevs[None, :] - elevs[:, None]) / 500.0, -4.0, 4.0).astype(np.float32)
    dwater = (wfrac_10km[None, :] - wfrac_10km[:, None]).astype(np.float32)
    edge_feat = np.stack([np.log1p(dist_km) / 5.0, dlat, dlon, delev, dwater], axis=-1).astype(np.float32)
    return dist_km, edge_feat


class _EdgeConvMPNNLayer(nn.Module):
    """Inductive EdgeConv / Message-Passing layer with mean+max neighbor aggregation."""

    def __init__(self, hidden: int, edge_dim: int = 5, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.upd_mlp[-1].weight)
        nn.init.zeros_(self.upd_mlp[-1].bias)

    def forward(
        self,
        h_all: torch.Tensor,      # (B_snap, S, H)
        nbr_idx: torch.Tensor,    # (B_snap, S, K) long
        nbr_valid: torch.Tensor,  # (B_snap, S, K) float {0,1}
        edge_feat: torch.Tensor,  # (B_snap, S, K, E)
    ) -> torch.Tensor:
        B_s, S, H = h_all.shape
        K = nbr_idx.shape[2]
        h_n = self.norm(h_all)

        # Gather neighbor embeddings (B_snap, S, K, H)
        b_arange = torch.arange(B_s, device=h_all.device)[:, None, None]
        h_j = h_n[b_arange, nbr_idx]
        h_i = h_n.unsqueeze(2).expand(B_s, S, K, H)
        m_in = torch.cat([h_i, h_j - h_i, edge_feat], dim=-1)
        msg = self.msg_mlp(m_in)

        mask = nbr_valid.unsqueeze(-1)
        denom = mask.sum(dim=2).clamp_min(1.0)
        msg_mean = (msg * mask).sum(dim=2) / denom

        msg_masked = msg.masked_fill(mask < 0.5, -1e4)
        msg_max = msg_masked.amax(dim=2)
        has_any = (mask.sum(dim=2) > 0.5).float()
        msg_max = msg_max * has_any

        upd = self.upd_mlp(torch.cat([h_n, msg_mean, msg_max], dim=-1))
        return h_all + upd


class SpatialGNNPostProcessor(nn.Module):
    """
    Inductive k-NN Spatial Graph Neural Network post-processor (Feik et al. 2024 style).
    Operates cleanly over batches of (init_date, lead) graph snapshots with zero
    transductive leakage: every node connects ONLY to its k=8 nearest active
    allowed-training stations in that snapshot.
    """

    def __init__(
        self,
        ens_feat_dim: int = 42,
        static_geo_dim: int = 10,
        edge_dim: int = 5,
        hidden: int = 128,
        n_layers: int = 2,
        k: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.hidden = hidden
        self.k = k
        self.node_proj = nn.Sequential(
            nn.Linear(ens_feat_dim + static_geo_dim + 4, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([_EdgeConvMPNNLayer(hidden, edge_dim=edge_dim, dropout=dropout) for _ in range(n_layers)])
        self.heads = CoupledProbabilisticHeads(hidden=hidden)

    def forward_snapshot_batch(
        self,
        node_x: torch.Tensor,          # (B_s, S, 56)
        ctx_active: torch.Tensor,      # (B_s, S) bool (only observed allowed-train stations!)
        query_active: torch.Tensor,    # (B_s, S) bool (target rows for loss/eval)
        edge_static: torch.Tensor,     # (S, S, 5)
        dist_km: torch.Tensor,         # (S, S)
        query_flat_batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        B_s, S, _ = node_x.shape
        device = node_x.device
        K = min(self.k, max(1, S - 1))

        # Mask out self-loops and non-context stations strictly (inductive guarantee!)
        eye = torch.eye(S, device=device, dtype=torch.bool).unsqueeze(0)
        avail = ctx_active.unsqueeze(1).expand(B_s, S, S) & (~eye)  # (B_s, S, S)
        # Rank strictly by availability first, then smallest geographic distance
        neg_d = -dist_km.unsqueeze(0) / (float(dist_km.max().item()) + 1.0)
        scores = avail.float() * 2.0 + neg_d
        _, nbr_idx = torch.topk(scores, k=K, dim=-1)  # (B_s, S, K)
        nbr_valid = torch.gather(avail, dim=2, index=nbr_idx).float()

        # Gather static edge features (S, S, 5) -> (B_s, S, K, 5)
        s_idx = torch.arange(S, device=device)[None, :, None].expand(B_s, S, K)
        e_ij = edge_static[s_idx, nbr_idx]

        h = self.node_proj(node_x)
        for lyr in self.layers:
            # Ensure non-context nodes never carry stale self info to neighbors (already guaranteed by avail!)
            h = lyr(h, nbr_idx, nbr_valid, e_ij)

        h_q = h[query_active]  # (N_query, H)
        return self.heads(h_rain=h_q, h_cont=h_q, batch=query_flat_batch, aux=None, use_phys_inject=False)


# =============================================================================
# 4. FULL-489K MULTI-SEED GBDT BASELINE (LIGHTGBM OR SKLEARN HISTGBR)
# =============================================================================
def _detect_gbdt_backend(requested: str = "auto") -> str:
    if requested == "sklearn":
        return "sklearn"
    if requested == "lightgbm":
        import lightgbm  # noqa: F401
        return "lightgbm"
    try:
        import lightgbm  # noqa: F401
        return "lightgbm"
    except ImportError:
        return "sklearn"


def _gbdt_features(ds: dict) -> np.ndarray:
    return np.column_stack([
        ds["ens_feats"],
        ds["static_geo"],
        ds["regime_feats"],
        ds["lead_day"].astype(np.float32) / 14.0,
    ]).astype(np.float32)


def _train_single_seed_gbdt(
    X_all: np.ndarray,
    ds: dict,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    backend: str,
    max_iter: int = 400,
    n_jobs: int = 2,
    early_stopping_rounds: int = 20,
    part_dir=None,
) -> dict[str, np.ndarray]:
    t0 = time.time()
    X_te = X_all[te_idx]
    out: dict[str, np.ndarray] = {}

    rm_tr = tr_idx[np.isfinite(ds["y_rain"][tr_idx])]
    rm_va = va_idx[np.isfinite(ds["y_rain"][va_idx])]
    Xr, yr = X_all[rm_tr], ds["y_rain"][rm_tr]
    Xrv, yrv = X_all[rm_va], ds["y_rain"][rm_va]
    yr_log = np.log1p(np.maximum(0.0, yr))
    yrv_log = np.log1p(np.maximum(0.0, yrv))

    if backend == "lightgbm":
        import warnings
        import lightgbm as lgb
        warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
        if part_dir is not None:
            part_dir.mkdir(parents=True, exist_ok=True)

        cb = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        common = dict(
            n_estimators=max_iter, learning_rate=0.05, num_leaves=31,
            min_child_samples=80, reg_lambda=3.0, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, n_jobs=n_jobs, random_state=seed, verbose=-1,
        )
        p_rm = None if part_dir is None else part_dir / "rain_mean.npy"
        if p_rm is not None and p_rm.exists():
            out["rain_mean_mm"] = np.load(p_rm)
        else:
            m_rm = lgb.LGBMRegressor(objective="regression", **common)
            m_rm.fit(Xr, yr, eval_set=[(Xrv, yrv)], callbacks=cb)
            out["rain_mean_mm"] = np.maximum(0.0, m_rm.predict(X_te)).astype(np.float32)
            if p_rm is not None:
                np.save(p_rm, out["rain_mean_mm"])
            print(f"      [LGB s={seed}] rain_mean ({m_rm.best_iteration_}it) {time.time()-t0:.1f}s", flush=True)

        p_q9 = None if part_dir is None else part_dir / "rain_q9.npy"
        if p_q9 is not None and p_q9.exists():
            out["rain_quantiles_mm"] = np.load(p_q9)
        else:
            qs = []
            for qi, qv in enumerate(QUANTILES_9):
                pq = None if part_dir is None else part_dir / f"rain_q_{qi}.npy"
                if pq is not None and pq.exists():
                    qs.append(np.load(pq))
                else:
                    qm = lgb.LGBMRegressor(objective="quantile", alpha=qv, **common)
                    qm.fit(Xr, yr_log, eval_set=[(Xrv, yrv_log)], callbacks=cb)
                    arr = np.expm1(np.clip(qm.predict(X_te), 0.0, 6.0)).astype(np.float32)
                    if pq is not None:
                        np.save(pq, arr)
                    qs.append(arr)
            out["rain_quantiles_mm"] = np.sort(np.stack(qs, axis=1), axis=1).astype(np.float32)
            if p_q9 is not None:
                np.save(p_q9, out["rain_quantiles_mm"])
            print(f"      [LGB s={seed}] rain_q9 done {time.time()-t0:.1f}s", flush=True)

        p_p5 = None if part_dir is None else part_dir / "rain_p5.npy"
        if p_p5 is not None and p_p5.exists():
            out["rain_probs"] = np.load(p_p5)
        else:
            prs = []
            for th in RAIN_THRESH_5:
                y_b = (yr >= th).astype(np.int32)
                yv_b = (yrv >= th).astype(np.int32)
                if y_b.sum() < 10 or y_b.sum() == len(y_b):
                    prs.append(np.full(len(X_te), float(y_b.mean()), dtype=np.float32))
                    continue
                pm = lgb.LGBMClassifier(objective="binary", **common)
                pm.fit(Xr, y_b, eval_set=[(Xrv, yv_b)], callbacks=cb)
                prs.append(pm.predict_proba(X_te)[:, 1])
            out["rain_probs"] = np.minimum.accumulate(np.stack(prs, axis=1), axis=1).astype(np.float32)
            if p_p5 is not None:
                np.save(p_p5, out["rain_probs"])
            print(f"      [LGB s={seed}] rain_p5 done {time.time()-t0:.1f}s", flush=True)

        for v in CONT_VARS:
            pv = None if part_dir is None else part_dir / f"cont_{v}.npz"
            if pv is not None and pv.exists():
                d_v = np.load(pv)
                out[f"{v}_mu"] = d_v["mu"]
                out[f"{v}_sigma"] = d_v["sigma"]
                continue
            vm_tr = tr_idx[np.isfinite(ds[f"y_{v}"][tr_idx])]
            vm_va = va_idx[np.isfinite(ds[f"y_{v}"][va_idx])]
            base_tr = ds[f"{v}_cands"][vm_tr, 0]
            base_va = ds[f"{v}_cands"][vm_va, 0]
            base_te = ds[f"{v}_cands"][te_idx, 0]

            reg = lgb.LGBMRegressor(
                objective="regression", n_estimators=max_iter, learning_rate=0.05,
                num_leaves=31, min_child_samples=60, reg_lambda=3.0,
                subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                n_jobs=n_jobs, random_state=seed, verbose=-1,
            )
            reg.fit(
                X_all[vm_tr], ds[f"y_{v}"][vm_tr] - base_tr,
                eval_set=[(X_all[vm_va], ds[f"y_{v}"][vm_va] - base_va)],
                callbacks=cb,
            )
            mu_va = base_va + reg.predict(X_all[vm_va])
            mu_te = base_te + reg.predict(X_te)

            res_abs_va = np.abs(ds[f"y_{v}"][vm_va] - mu_va) * math.sqrt(math.pi / 2.0)
            s_feat_va = np.column_stack([ds[f"{v}_ens_std"][vm_va], ds["lead_day"][vm_va] / 14.0, ds["static_geo"][vm_va, 9]])
            s_feat_te = np.column_stack([ds[f"{v}_ens_std"][te_idx], ds["lead_day"][te_idx] / 14.0, ds["static_geo"][te_idx, 9]])
            s_reg = lgb.LGBMRegressor(
                objective="regression", n_estimators=80, learning_rate=0.05,
                num_leaves=15, min_child_samples=100, n_jobs=n_jobs, random_state=seed, verbose=-1,
            )
            s_reg.fit(s_feat_va, res_abs_va)
            out[f"{v}_mu"] = mu_te.astype(np.float32)
            out[f"{v}_sigma"] = np.clip(s_reg.predict(s_feat_te), 0.20, 12.0).astype(np.float32)
            if pv is not None:
                np.savez(pv, mu=out[f"{v}_mu"], sigma=out[f"{v}_sigma"])
            print(f"      [LGB s={seed}] {v} ({reg.best_iteration_}it) {time.time()-t0:.1f}s", flush=True)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        os.environ.setdefault("OMP_NUM_THREADS", str(n_jobs))
        use_es = len(Xr) >= 500
        hgb_kw = dict(
            max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=80, l2_regularization=3.0,
            early_stopping=use_es, validation_fraction=0.1 if use_es else None,
            n_iter_no_change=early_stopping_rounds, random_state=seed,
        )
        m_rm = HistGradientBoostingRegressor(**hgb_kw).fit(Xr, yr)
        out["rain_mean_mm"] = np.maximum(0.0, m_rm.predict(X_te)).astype(np.float32)

        qs = []
        for qv in QUANTILES_9:
            qm = HistGradientBoostingRegressor(loss="quantile", quantile=qv, **hgb_kw).fit(Xr, yr_log)
            qs.append(np.expm1(np.clip(qm.predict(X_te), 0.0, 6.0)))
        out["rain_quantiles_mm"] = np.sort(np.stack(qs, axis=1), axis=1).astype(np.float32)

        prs = []
        for th in RAIN_THRESH_5:
            y_b = (yr >= th).astype(np.int32)
            if y_b.sum() < 10 or y_b.sum() == len(y_b):
                prs.append(np.full(len(X_te), float(y_b.mean()), dtype=np.float32))
                continue
            pm = HistGradientBoostingClassifier(**hgb_kw).fit(Xr, y_b)
            prs.append(pm.predict_proba(X_te)[:, 1])
        out["rain_probs"] = np.minimum.accumulate(np.stack(prs, axis=1), axis=1).astype(np.float32)

        c_kw = dict(
            max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=60, l2_regularization=3.0,
            early_stopping=use_es, validation_fraction=0.1 if use_es else None,
            n_iter_no_change=early_stopping_rounds, random_state=seed,
        )
        for v in CONT_VARS:
            vm_tr = tr_idx[np.isfinite(ds[f"y_{v}"][tr_idx])]
            vm_va = va_idx[np.isfinite(ds[f"y_{v}"][va_idx])]
            base_tr = ds[f"{v}_cands"][vm_tr, 0]
            base_va = ds[f"{v}_cands"][vm_va, 0]
            base_te = ds[f"{v}_cands"][te_idx, 0]

            reg = HistGradientBoostingRegressor(**c_kw).fit(X_all[vm_tr], ds[f"y_{v}"][vm_tr] - base_tr)
            mu_va = base_va + reg.predict(X_all[vm_va])
            mu_te = base_te + reg.predict(X_te)

            res_abs_va = np.abs(ds[f"y_{v}"][vm_va] - mu_va) * math.sqrt(math.pi / 2.0)
            s_feat_va = np.column_stack([ds[f"{v}_ens_std"][vm_va], ds["lead_day"][vm_va] / 14.0, ds["static_geo"][vm_va, 9]])
            s_feat_te = np.column_stack([ds[f"{v}_ens_std"][te_idx], ds["lead_day"][te_idx] / 14.0, ds["static_geo"][te_idx, 9]])
            s_reg = HistGradientBoostingRegressor(
                max_iter=60, learning_rate=0.06, max_leaf_nodes=15,
                min_samples_leaf=min(100, max(10, len(s_feat_va) // 5)),
                early_stopping=False, random_state=seed,
            ).fit(s_feat_va, res_abs_va)
            out[f"{v}_mu"] = mu_te.astype(np.float32)
            out[f"{v}_sigma"] = np.clip(s_reg.predict(s_feat_te), 0.20, 12.0).astype(np.float32)

    print(f"    [GBDT-{backend} s={seed}] n_tr_rain={len(rm_tr):,} done in {time.time()-t0:.1f}s", flush=True)
    return out


def aggregate_prob_predictions(seed_preds: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Combine multi-seed predictions using mean quantiles/probs & exact law of total variance."""
    M = len(seed_preds)
    res: dict[str, np.ndarray] = {
        "rain_mean_mm": np.maximum(0.0, sum(p["rain_mean_mm"] for p in seed_preds) / M).astype(np.float32),
        "rain_quantiles_mm": np.sort(np.maximum(0.0, sum(p["rain_quantiles_mm"] for p in seed_preds) / M), axis=1).astype(np.float32),
        "rain_probs": np.minimum.accumulate(np.clip(sum(p["rain_probs"] for p in seed_preds) / M, 0.0, 1.0), axis=1).astype(np.float32),
    }
    for v in CONT_VARS:
        mu = (sum(p[f"{v}_mu"] for p in seed_preds) / M).astype(np.float32)
        tot_v = (sum(p[f"{v}_sigma"] ** 2 + p[f"{v}_mu"] ** 2 for p in seed_preds) / M) - mu ** 2
        res[f"{v}_mu"] = mu
        res[f"{v}_sigma"] = np.sqrt(np.maximum(tot_v, 0.04)).astype(np.float32)
    return res


def train_infer_gbdt_full489k(
    ds: dict,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seeds: tuple[int, ...] = (42, 137, 2026),
    backend: str = "auto",
    max_iter: int = 400,
    n_jobs: int = 2,
    early_stopping_rounds: int = 20,
    cache_prefix=None,
) -> tuple[dict[str, np.ndarray], str]:
    """
    FIX #5: Full-489k (ZERO row subsampling!) multi-seed GBDT baseline with early stopping.
    Supports optional per-seed `.npz` checkpoint caching via `cache_prefix` (Path).
    """
    chosen = _detect_gbdt_backend(backend)
    X_all = _gbdt_features(ds)
    print(
        f"  [GBDT-Full] backend={chosen} | n_tr={len(tr_idx):,} (ZERO subsampling!) | "
        f"n_va={len(va_idx):,} | n_te={len(te_idx):,} | seeds={seeds} | max_iter={max_iter} | n_jobs={n_jobs}",
        flush=True,
    )
    preds = []
    for sd in seeds:
        cpath = None if cache_prefix is None else cache_prefix.parent / f"{cache_prefix.name}_s{sd}.npz"
        if cpath is not None and cpath.exists():
            preds.append(dict(np.load(cpath)))
            print(f"    [Cache] Loaded {cpath.name}", flush=True)
            continue
        pdir = None if cache_prefix is None else cache_prefix.parent / f"_{cache_prefix.name}_s{sd}_parts"
        p = _train_single_seed_gbdt(
            X_all, ds, tr_idx, va_idx, te_idx, seed=sd, backend=chosen,
            max_iter=max_iter, n_jobs=n_jobs, early_stopping_rounds=early_stopping_rounds,
            part_dir=pdir,
        )
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cpath, **p)
        if pdir is not None and pdir.exists():
            import shutil
            shutil.rmtree(pdir, ignore_errors=True)
        preds.append(p)
    return aggregate_prob_predictions(preds), chosen
