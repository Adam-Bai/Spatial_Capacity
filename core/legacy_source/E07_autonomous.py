import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path
from datetime import datetime
import gzip

import h5py
import numpy as np
import pandas as pd

from scipy.sparse import csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    precision_recall_fscore_support
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================================
# 0. Configuration
# ======================================

SAMPLE = "M2"
SEEDS = [42, 123, 2026]
K = 4
D = 64

ROOT = Path("data/geo/raw")

SOURCE = Path(
    "results/E05_histology/M2_20261125_161926"
)

OUT = Path("results/E07_autonomous") / (
    SAMPLE + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

# ======================================
# 1. Load RNA counts
# ======================================

path = next(ROOT.glob(
    f"*_{SAMPLE}_filtered_feature_bc_matrix.h5"
))

prefix = path.name.replace(
    "_filtered_feature_bc_matrix.h5", ""
)

with h5py.File(path, "r") as f:

    m = f["matrix"]

    X = csc_matrix(
        (
            m["data"][:],
            m["indices"][:],
            m["indptr"][:]
        ),
        shape=tuple(m["shape"][:])
    )

    barcodes = np.array([
        b.decode() for b in m["barcodes"][:]
    ])

    if "feature_type" in m["features"]:

        types = np.array([
            g.decode()
            for g in m["features/feature_type"][:]
        ])

        X = X[types == "Gene Expression", :]

X = X.T.tocsr().astype(np.float32)

X.sum_duplicates()
X.eliminate_zeros()

umi = np.asarray(
    X.sum(axis=1)
).ravel()

N = len(barcodes)

print("RNA:", X.shape)

# Preserve all spots
Xlog = X.multiply(
    (1e4 / np.maximum(umi, 1))[:, None]
).tocsr()

Xlog.data = np.log1p(Xlog.data)

mu = np.asarray(
    Xlog.mean(axis=0)
).ravel()

var = (
    np.asarray(
        Xlog.power(2).mean(axis=0)
    ).ravel() - mu ** 2
)

hvg = np.argsort(var)[-3000:]

RNA = Xlog[:, hvg].toarray()

# ======================================
# 2. Load and align histology
# ======================================

with np.load(
    SOURCE / "multiscale_features.npz",
    allow_pickle=False
) as data:

    H = data["embedding"]
    image_barcodes = data["barcode"].astype(str)
    scales = data["scales"]

assert len(set(image_barcodes)) == N
assert set(image_barcodes) == set(barcodes)

order = pd.Index(image_barcodes).get_indexer(
    barcodes
)

assert (order >= 0).all()

H = H[order]

assert H.shape == (N, 3, 1024)
assert scales.tolist() == [55, 100, 200]
assert np.isfinite(H).all()

print("Histology:", H.shape)
print("Barcode alignment: PASS")

# ======================================
# 3. Spatial positions and labels
# ======================================

def read_auto(path, **kwargs):

    with open(path, "rb") as f:
        magic = f.read(2)

    opener = (
        gzip.open if magic == b"\x1f\x8b"
        else open
    )

    with opener(path, "rt") as f:
        return pd.read_csv(f, **kwargs)


pos = read_auto(
    ROOT / f"{prefix}_tissue_positions_list.csv.gz",
    header=None
)

if str(pos.iloc[0, 0]).lower() == "barcode":
    pos = pos.iloc[1:].copy()

pos.columns = [
    "barcode", "in_tissue",
    "array_row", "array_col",
    "pixel_row", "pixel_col"
]

for c in pos.columns[1:]:
    pos[c] = pd.to_numeric(pos[c])

ann = read_auto(
    ROOT / f"{prefix}_pathologist_annotations.csv.gz",
    keep_default_na=False
)

ann.columns = [
    str(c).strip().lower()
    for c in ann.columns
]

meta = pd.DataFrame({
    "barcode": barcodes,
    "umi": umi
})

meta = meta.merge(
    pos,
    on="barcode",
    validate="one_to_one"
)

meta = meta.merge(
    ann,
    on="barcode",
    validate="one_to_one"
)

assert meta.barcode.tolist() == barcodes.tolist()

meta["label"] = (
    meta.annotations.astype(str)
    .str.strip()
    .str.casefold()
    .str.replace("tumour", "tumor")
    .str.replace("artefacts", "artifacts")
)

valid = (
    ~meta.label.isin(["", "blank", "artifacts"])
    & ~meta.label.str.contains(r"\*|\?", regex=True)
).to_numpy()

classes = sorted(
    meta.loc[valid, "label"].unique()
)

assert len(classes) == K, classes
assert valid.sum() == 1630, valid.sum()

y = pd.Categorical(
    meta.label,
    categories=classes
).codes

print("Valid spots:", valid.sum())
print("Classes:", classes)

# ======================================
# 4. Physical adjacency
# ======================================

lookup = {
    (r.array_row, r.array_col): i
    for i, r in meta.iterrows()
}

edges_i = []
edges_j = []

for i, r in meta.iterrows():

    for dr, dc in [
        (0, 2), (0, -2),
        (1, 1), (1, -1),
        (-1, 1), (-1, -1)
    ]:

        j = lookup.get((
            r.array_row + dr,
            r.array_col + dc
        ))

        if j is not None:

            edges_i.append(i)
            edges_j.append(j)

ei = np.asarray(edges_i)
ej = np.asarray(edges_j)

print("Spatial directed edges:", len(ei))

# Interface labels are only for evaluation
different = np.zeros(N, dtype=int)
neighbors = np.zeros(N, dtype=int)

keep = valid[ei] & valid[ej]

np.add.at(neighbors, ei[keep], 1)

np.add.at(
    different,
    ei[keep],
    (y[ei[keep]] != y[ej[keep]]).astype(int)
)

meta["zone"] = "undetermined"

meta.loc[
    valid & (neighbors >= 3) & (different == 0),
    "zone"
] = "interior"

meta.loc[
    valid & (neighbors >= 3) & (different > 0),
    "zone"
] = "interface"

meta.to_csv(
    OUT / "spot_metadata.csv",
    index=False
)

# ======================================
# 5. Feature representations
# ======================================

def project(x, seed):

    z = PCA(
        n_components=D,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(x)

    return normalize(z).astype(np.float32)


def fuse(*arrays):

    # Equal block weighting before concatenation
    return normalize(
        np.column_stack(arrays)
    )


# UMI preserved as an optional input channel.
# Never used to exclude spots or prescribe dimensions.

u = np.log1p(umi)

mad = np.median(
    np.abs(u - np.median(u))
)

u = (
    u - np.median(u)
) / max(1.4826 * mad, 1e-6)

u = np.clip(u, -3, 3) / 3

# ======================================
# 6. Graph construction
# ======================================

def knn_graph(z, k=15):

    nn = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean"
    ).fit(z)

    dist, idx = nn.kneighbors(z)

    rr, cc, dd = [], [], []

    for i in range(N):

        sel = idx[i] != i

        js = idx[i][sel][:k]
        ds = dist[i][sel][:k]

        rr.extend([i] * len(js))
        cc.extend(js.tolist())
        dd.extend(ds.tolist())

    rr = np.asarray(rr)
    cc = np.asarray(cc)
    dd = np.asarray(dd)

    bandwidth = np.zeros(N)

    np.maximum.at(
        bandwidth, rr, dd
    )

    weights = np.exp(
        -(dd ** 2) /
        np.maximum(
            bandwidth[rr] * bandwidth[cc],
            1e-8
        )
    )

    A = csr_matrix(
        (weights, (rr, cc)),
        shape=(N, N)
    )

    return A.maximum(A.T)


def spatial_graph(z):

    distance = (
        (z[ei] - z[ej]) ** 2
    ).sum(axis=1)

    tau = max(
        np.median(distance), 1e-8
    )

    weights = np.exp(-distance / tau)

    return csr_matrix(
        (weights, (ei, ej)),
        shape=(N, N)
    )


def graph_scale(A):

    return A / max(
        float(A.sum()) / N, 1e-8
    )


def spectral_cluster(A, seed):

    A = A.maximum(A.T).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    inv = diags(
        1 / np.sqrt(np.maximum(degree, 1e-8))
    )

    S = inv @ A @ inv

    _, vectors = eigsh(
        S,
        k=K,
        which="LA",
        tol=1e-5,
        v0=np.random.default_rng(seed).normal(size=N)
    )

    embedding = normalize(vectors)

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(embedding)

    return pred, embedding


# ======================================
# 7. Evaluation
# ======================================

records = []
regional = []

def evaluate(name, pred, seed):

    ari = adjusted_rand_score(
        y[valid], pred[valid]
    )

    nmi = normalized_mutual_info_score(
        y[valid], pred[valid]
    )

    ami = adjusted_mutual_info_score(
        y[valid], pred[valid]
    )

    # Match cluster identities for region F1 only
    cm = np.zeros((K, K), dtype=int)

    np.add.at(
        cm,
        (y[valid], pred[valid]),
        1
    )

    rr, cc = linear_sum_assignment(-cm)

    mapping = np.empty(K, dtype=int)
    mapping[cc] = rr

    matched = mapping[pred]

    _, recall, f1, _ = (
        precision_recall_fscore_support(
            y[valid],
            matched[valid],
            labels=np.arange(K),
            zero_division=0
        )
    )

    interface = meta.zone.eq(
        "interface"
    ).to_numpy()

    interior = meta.zone.eq(
        "interior"
    ).to_numpy()

    records.append({
        "method": name,
        "seed": seed,
        "ARI": ari,
        "NMI": nmi,
        "AMI": ami,
        "interface_accuracy":
            (matched[interface] == y[interface]).mean(),
        "interior_accuracy":
            (matched[interior] == y[interior]).mean()
    })

    for k, label in enumerate(classes):

        regional.append({
            "method": name,
            "seed": seed,
            "label": label,
            "F1": f1[k],
            "recall": recall[k]
        })

    np.savez_compressed(
        OUT / f"{name}_{seed}.npz",
        barcode=barcodes,
        cluster=pred
    )

    print(
        f"{name:30s} "
        f"ARI={ari:.4f} "
        f"NMI={nmi:.4f}",
        flush=True
    )


# ======================================

# ======================================
# E06 Dynamic Graph Transformer
# ======================================

import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--seeds", nargs="+", type=int, default=[42])
parser.add_argument("--warmup", type=int, default=0)
parser.add_argument(
    "--modes", nargs="+",
    choices=["fixed64", "fixed128", "dynamic"],
    default=["fixed64", "fixed128", "dynamic"]
)
args = parser.parse_args()

DEVICE = torch.device("cuda")

WIDTH = 128
BLOCK = 32
LAYERS = 3
HEADS = 4

assert torch.cuda.is_available()

torch.set_float32_matmul_precision("high")

print("\n===== E06 TRAINING START =====", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Epochs:", args.epochs)
print("Seeds:", args.seeds)

def tensor(x):
    return torch.as_tensor(
        x, dtype=torch.float32, device=DEVICE
    )

def standardize(x):
    x = x.astype(np.float32)
    x = x - x.mean(axis=0)
    return x / max(np.sqrt(np.mean(x ** 2)), 1e-6)

inputs = [
    tensor(standardize(RNA)),
    tensor(standardize(H[:, 0])),
    tensor(standardize(H[:, 1])),
    tensor(standardize(H[:, 2]))
]

input_dims = [x.shape[1] for x in inputs]

# ======================================
# 1. Dynamic width router
# ======================================

class WidthRouter(nn.Module):

    def __init__(self):
        super().__init__()

        self.score = nn.Sequential(
            nn.Linear(WIDTH, 64),
            nn.GELU(),
            nn.Linear(64, 3)
        )

    def forward(self, h, mode, override=None):

        n = len(h)

        if override is not None:

            dims = override

            mask = (
                torch.arange(WIDTH, device=h.device)[None, :]
                < dims[:, None]
            ).float()

            return mask, dims

        if mode in ["fixed64", "fixed128"]:

            d = 64 if mode == "fixed64" else 128

            dims = torch.full(
                (n,), d,
                device=h.device,
                dtype=torch.long
            )

            mask = (
                torch.arange(WIDTH, device=h.device)[None, :]
                < dims[:, None]
            ).float()

            return mask, dims

        raw = self.score(h)

        s1 = raw[:, 0]

        s2 = s1 - (
            0.1 * F.softplus(raw[:, 1]) + 1e-4
        )

        s3 = s2 - (
            0.1 * F.softplus(raw[:, 2]) + 1e-4
        )

        scores = torch.stack([s1, s2, s3], dim=1)

        flat = scores.reshape(-1)

        values, indices = torch.topk(flat, k=n)

        hard = torch.zeros_like(flat)
        hard.scatter_(0, indices, 1.0)
        hard = hard.view(n, 3)

        threshold = values[-1].detach()

        soft = torch.sigmoid(
            (scores - threshold) / 0.25
        )

        gates = hard + (soft - soft.detach())

        base = torch.ones(
            n, BLOCK, device=h.device
        )

        mask = torch.cat([
            base,
            gates.repeat_interleave(BLOCK, dim=1)
        ], dim=1)

        dims = (
            BLOCK * (1 + hard.sum(dim=1))
        ).long()

        assert int(dims.sum()) == n * 64

        return mask, dims


# ======================================
# 2. Dynamic graph attention
# ======================================

class DynamicGraphBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.router = WidthRouter()

        self.qkv = nn.Linear(
            WIDTH, WIDTH * 3, bias=False
        )

        self.proj = nn.Linear(WIDTH, WIDTH)

        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)

        self.ffn = nn.Sequential(
            nn.Linear(WIDTH, WIDTH * 2),
            nn.GELU(),
            nn.Linear(WIDTH * 2, WIDTH)
        )

    def forward(self, h, graph_bias, mode,
                override=None):

        mask, dims = self.router(
            h, mode, override
        )

        h = h * mask

        n = len(h)

        qkv = self.qkv(h).view(
            n, 3, HEADS, WIDTH // HEADS
        )

        q, k, v = [
            t.permute(1, 0, 2).unsqueeze(0)
            for t in qkv.unbind(dim=1)
        ]

        msg = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=graph_bias,
            dropout_p=0.0
        )

        msg = (
            msg.squeeze(0)
            .transpose(0, 1)
            .reshape(n, WIDTH)
        )

        h = self.norm1(
            h + self.proj(msg)
        ) * mask

        h = self.norm2(
            h + self.ffn(h)
        ) * mask

        return h, dims


# ======================================
# 3. Multimodal dynamic model
# ======================================

class DynamicModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, WIDTH),
                nn.LayerNorm(WIDTH)
            )
            for d in input_dims
        ])

        self.modality_embedding = nn.Parameter(
            torch.randn(4, WIDTH) * 0.02
        )

        self.cross_attention = nn.MultiheadAttention(
            WIDTH, HEADS, batch_first=True
        )

        self.fusion_norm = nn.LayerNorm(WIDTH)

        self.blocks = nn.ModuleList([
            DynamicGraphBlock()
            for _ in range(LAYERS)
        ])

        self.cluster_head = nn.Linear(WIDTH, K)

        self.metric_head = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.GELU(),
            nn.Linear(128, 64)
        )

        self.decoder = nn.Sequential(
            nn.Linear(WIDTH, 256),
            nn.GELU(),
            nn.Linear(256, 4 * D)
        )

    def forward(self, xs, graph_bias, mode,
                augment=False, overrides=None):

        tokens = []

        for j, (encoder, x) in enumerate(
            zip(self.encoders, xs)
        ):

            if augment:
                x = x * (torch.rand_like(x) > 0.15)

            tokens.append(
                encoder(x) + self.modality_embedding[j]
            )

        tokens = torch.stack(tokens, dim=1)

        attn, _ = self.cross_attention(
            tokens, tokens, tokens,
            need_weights=False
        )

        h = self.fusion_norm(
            tokens + attn
        ).mean(dim=1)

        dimensions = []

        for layer, block in enumerate(self.blocks):

            override = (
                None if overrides is None
                else overrides[:, layer]
            )

            h, dims = block(
                h, graph_bias, mode, override
            )

            dimensions.append(dims)

        return (
            h,
            self.cluster_head(h),
            self.decoder(h),
            torch.stack(dimensions, dim=1)
        )


# ======================================
# 4. Training objective
# ======================================


def training_loss(model, mode, graph_bias,
                  target, teacher, prior,
                  edge_i, edge_j, edge_w, epoch):

    z, logits, rec, dims = model(
        inputs, graph_bias, mode
    )

    za, logits_a, rec_a, _ = model(
        inputs, graph_bias, mode,
        augment=True
    )

    p = logits.softmax(dim=1)
    pa = logits_a.softmax(dim=1)

    # ==================================
    # 1. Differentiable normalized cut
    # ==================================

    A = graph_bias.exp()
    A.fill_diagonal_(0)

    degree = A.sum(dim=1)

    def normalized_cut(q):

        association = (
            q * (A @ q)
        ).sum(dim=0)

        volume = (
            degree[:, None] * q
        ).sum(dim=0)

        return 1 - (
            association /
            volume.clamp_min(1e-8)
        ).mean()

    loss_graph = (
        normalized_cut(p)
        + normalized_cut(pa)
    ) / 2

    # ==================================
    # 2. Multiview contrastive learning
    # ==================================

    u = F.normalize(
        model.metric_head(z), dim=1
    )

    v = F.normalize(
        model.metric_head(za), dim=1
    )

    sim = (u @ v.T) / 0.15

    # Exclude graph neighbors from negatives
    forbidden = torch.isfinite(
        graph_bias
    ).clone()

    forbidden.fill_diagonal_(False)

    sim = sim.masked_fill(
        forbidden, -float("inf")
    )

    identity = torch.arange(
        len(z), device=z.device
    )

    loss_contrast = (
        F.cross_entropy(sim, identity)
        + F.cross_entropy(sim.T, identity)
    ) / 2

    # ==================================
    # 3. Multimodal reconstruction
    # ==================================

    loss_rec = (
        F.mse_loss(rec, target)
        + F.mse_loss(rec_a, target)
    ) / 2

    # ==================================
    # 4. Prediction consistency
    # ==================================

    loss_cons = (
        F.kl_div(
            logits_a.log_softmax(dim=1),
            p.detach(),
            reduction="batchmean"
        )
        +
        F.kl_div(
            logits.log_softmax(dim=1),
            pa.detach(),
            reduction="batchmean"
        )
    ) / 2

    # ==================================
    # 5. Confident assignments
    # ==================================

    loss_entropy = -(
        p * p.clamp_min(1e-8).log()
    ).sum(dim=1).mean()

    # Prevent empty clusters without
    # forcing equal cluster populations.
    mean_p = p.mean(dim=0)

    loss_occupancy = (
        F.relu(0.05 - mean_p) / 0.05
    ).square().mean()

    # ==================================
    # 6. Optional teacher warmup
    # ==================================

    teacher_weight = 0.0

    if args.warmup > 0 and epoch < args.warmup:

        teacher_weight = (
            1.0 - epoch / args.warmup
        )

    loss_teacher = F.cross_entropy(
        logits, teacher
    )

    # ==================================
    # 7. Total objective
    # ==================================

    loss = (
        1.0 * loss_graph
        + 0.2 * loss_contrast
        + 0.5 * loss_rec
        + 0.2 * loss_cons
        + 0.05 * loss_entropy
        + 0.2 * loss_occupancy
        + teacher_weight * loss_teacher
    )

    return loss, dims


# ======================================
# Main training
# ======================================

width_records = []
history = []

total_epochs = len(args.seeds) * len(args.modes) * args.epochs

completed = 0
started = time.time()

def save_results():

    df = pd.DataFrame(records)

    df.to_csv(
        OUT / "metrics.csv", index=False
    )

    pd.DataFrame(regional).to_csv(
        OUT / "regional_metrics.csv", index=False
    )

    pd.DataFrame(width_records).to_csv(
        OUT / "width_distribution.csv", index=False
    )

    pd.DataFrame(history).to_csv(
        OUT / "training_history.csv", index=False
    )

    summary = df.groupby("method").agg(
        ARI=("ARI", "mean"),
        NMI=("NMI", "mean"),
        AMI=("AMI", "mean"),
        interface=("interface_accuracy", "mean"),
        interior=("interior_accuracy", "mean")
    )

    summary.to_csv(OUT / "summary.csv")

    return summary


for seed in args.seeds:

    print(f"\n===== SEED {seed} =====", flush=True)

    zr = project(RNA, seed)

    h55 = project(H[:, 0], seed)
    h100 = project(H[:, 1], seed)
    h200 = project(H[:, 2], seed)

    zh = fuse(h55, h100, h200)
    joint = fuse(zr, zh)

    Aj = graph_scale(knn_graph(joint))
    As = graph_scale(spatial_graph(joint))

    A = 0.5 * Aj + 0.5 * As

    teacher_np, _ = spectral_cluster(A, seed)

    evaluate("spectral_teacher", teacher_np, seed)

    teacher = torch.as_tensor(
        teacher_np,
        dtype=torch.long,
        device=DEVICE
    )

    prior = (
        torch.bincount(teacher, minlength=K).float() + 1
    )

    prior = prior / prior.sum()

    target = tensor(
        np.column_stack([
            zr, h55, h100, h200
        ]) * np.sqrt(D)
    )

    dense = A.toarray().astype(np.float32)
    np.fill_diagonal(dense, 0.1)

    graph_bias = np.full_like(dense, -np.inf)

    present = dense > 0

    graph_bias[present] = np.log(dense[present])
    graph_bias = tensor(graph_bias)

    edge_i = torch.as_tensor(
        ei, dtype=torch.long, device=DEVICE
    )

    edge_j = torch.as_tensor(
        ej, dtype=torch.long, device=DEVICE
    )

    edge_w = tensor(
        np.asarray(As[ei, ej]).reshape(-1)
    )

    for mode in args.modes:

        torch.manual_seed(seed)

        print(f"\nTraining: {mode}", flush=True)

        model = DynamicModel().to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=5e-4,
            weight_decay=1e-4
        )

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs,
                eta_min=5e-5
            )
        )

        torch.cuda.reset_peak_memory_stats()

        for epoch in range(args.epochs):

            model.train()

            optimizer.zero_grad(set_to_none=True)

            loss, dims = training_loss(
                model, mode, graph_bias,
                target, teacher, prior,
                edge_i, edge_j, edge_w, epoch
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()
            scheduler.step()

            completed += 1

            progress = 100 * completed / total_epochs

            loss_value = loss.item()

            memory = (
                torch.cuda.max_memory_allocated()
                / 1024 ** 3
            )

            history.append({
                "seed": seed,
                "mode": mode,
                "epoch": epoch + 1,
                "loss": loss_value,
                "mean_width": dims.float().mean().item(),
                "progress": progress,
                "peak_memory_gb": memory
            })

            if (
                epoch == 0
                or (epoch + 1) % 10 == 0
                or epoch + 1 == args.epochs
            ):

                print(
                    f"[{progress:6.2f}%] "
                    f"seed={seed} "
                    f"{mode:9s} "
                    f"epoch={epoch+1}/{args.epochs} "
                    f"loss={loss_value:.5f} "
                    f"VRAM={memory:.2f}GB "
                    f"elapsed={(time.time()-started)/60:.1f}min",
                    flush=True
                )

                pd.DataFrame(history).to_csv(
                    OUT / "training_history.csv",
                    index=False
                )

        # ==================================
        # Evaluation
        # ==================================

        model.eval()

        with torch.inference_mode():

            z, logits, _, dims = model(
                inputs, graph_bias, mode
            )

        outputs = [(mode, z, logits, dims)]

        if mode == "dynamic":

            # Shuffle exact learned width distributions
            # independently at each layer.
            shuffled_dims = torch.stack([
                dims[
                    torch.randperm(N, device=DEVICE),
                    layer
                ]
                for layer in range(LAYERS)
            ], dim=1)

            with torch.inference_mode():

                zs, ls, _, ds = model(
                    inputs,
                    graph_bias,
                    mode,
                    overrides=shuffled_dims
                )

            outputs.append(
                ("shuffled", zs, ls, ds)
            )

        for name, z, logits, dims in outputs:

            pred = logits.argmax(
                dim=1
            ).cpu().numpy()

            Z = z.cpu().numpy()
            dimension = dims.cpu().numpy()

            evaluate(name + "_head", pred, seed)

            pred_km = KMeans(
                n_clusters=K,
                n_init=30,
                random_state=seed
            ).fit_predict(normalize(Z))

            evaluate(
                name + "_embedding",
                pred_km,
                seed
            )

            np.savez_compressed(
                OUT / f"{name}_{seed}_state.npz",
                embedding=Z,
                dimensions=dimension,
                barcode=barcodes
            )

            for layer in range(LAYERS):

                d = dimension[:, layer]

                print(
                    name,
                    "layer", layer + 1,
                    "mean", d.mean(),
                    "counts",
                    dict(zip(*np.unique(
                        d, return_counts=True
                    ))),
                    flush=True
                )

                for width in [32, 64, 96, 128]:

                    width_records.append({
                        "seed": seed,
                        "mode": name,
                        "layer": layer + 1,
                        "width": width,
                        "fraction": (d == width).mean(),
                        "mean_width": d.mean()
                    })

        torch.save(
            model.state_dict(),
            OUT / f"{mode}_{seed}.pt"
        )

        save_results()

        del model, optimizer, scheduler, outputs

        torch.cuda.empty_cache()

# ======================================
# 6. Final results
# ======================================

summary = save_results()

print("\n===== DYNAMIC TRANSFORMER =====")
print(summary.round(4).to_string())
print("\nFinished:", OUT)

