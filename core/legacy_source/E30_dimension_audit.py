import argparse
import json
import random

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits


# ==========================================
# 0. Configuration
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples", nargs="+", default=["all"]
)

parser.add_argument(
    "--models", nargs="+",
    default=[
        "FusionTransformer",
        "GraphTransformer",
        "GraphLoop"
    ],
    choices=[
        "FusionTransformer",
        "GraphTransformer",
        "GraphLoop"
    ]
)

parser.add_argument(
    "--mode",
    choices=["local", "joint", "transfer"],
    default="local"
)

parser.add_argument(
    "--holdout", nargs="+", default=[]
)

parser.add_argument(
    "--adapt-epochs", type=int, default=0
)

parser.add_argument(
    "--epochs", type=int, default=100
)

parser.add_argument(
    "--seeds", nargs="+", type=int,
    default=[42]
)

parser.add_argument(
    "--dim", type=int, default=128
)

parser.add_argument(
    "--heads", type=int, default=4
)

parser.add_argument(
    "--loops", type=int, default=3
)

parser.add_argument(
    "--lr", type=float, default=3e-4
)

parser.add_argument(
    "--threads", type=int, default=4
)

parser.add_argument("--checkpoint-dir", required=True)
parser.add_argument("--dims", nargs="+", type=int, default=[4,8,16,32,64,96,128])
args = parser.parse_args()

assert args.dim % args.heads == 0
assert args.epochs > 0
assert args.loops > 0
assert args.adapt_epochs >= 0

ROOT = Path.cwd()

BASE = ROOT / "results/E26_frozen_fusion"

MANIFEST = pd.read_csv(
    ROOT / "results/E25_assets/manifest.csv"
).set_index("sample")

OUT = (
    ROOT / "results/E30_dimension_audit"
    / (
        args.mode + "_" +
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
)

OUT.mkdir(parents=True, exist_ok=False)

(OUT / "config.json").write_text(
    json.dumps(vars(args), indent=2)
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(args.threads)

VIEW_NAMES = [
    "scGPT",
    "HE55",
    "HE100",
    "HE200",
    "HE400",
    "HE800"
]

INPUT_DIMS = [512, 1024, 1024, 1024, 1024, 1024]

M = len(INPUT_DIMS)

print("Device:", DEVICE)
print("Output:", OUT)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 1. Dataset availability
# ==========================================

def available_samples():

    samples = []

    for sample, row in MANIFEST.iterrows():

        if row.status != "COMPLETE":
            continue

        folder = BASE / sample

        path = folder / "status.json"

        if not path.exists():
            print("Missing E26:", sample)
            continue

        status = json.loads(path.read_text())

        if status["status"] != "COMPLETE":
            print("Excluded:", sample, status["status"])
            continue

        required = [
            "rna_assets.npz",
            "spatial_graph.npz",
            "expression_graph.npz"
        ]

        assert all(
            (folder / f).exists()
            for f in required
        ), sample

        samples.append(sample)

    return sorted(
        samples,
        key=lambda x: int(x[1:])
    )


AVAILABLE = available_samples()

SAMPLES = (
    AVAILABLE
    if args.samples == ["all"]
    else args.samples
)

assert set(SAMPLES) <= set(AVAILABLE), (
    "Unavailable samples:",
    set(SAMPLES) - set(AVAILABLE)
)

assert len(SAMPLES) == len(set(SAMPLES))
assert len(SAMPLES) > 0

print("Samples:", SAMPLES)


# ==========================================
# 2. Barcode-aligned feature loading
# ==========================================

def aligned_embedding(path, ids):

    with np.load(
        path, allow_pickle=False
    ) as f:

        source_ids = f["barcode"].astype(str)

        assert len(source_ids) == len(ids)
        assert len(set(source_ids)) == len(ids)

        order = pd.Index(
            source_ids
        ).get_indexer(ids)

        assert (order >= 0).all()

        z = f["embedding"][order]

    z = np.asarray(z, dtype=np.float32)

    assert np.isfinite(z).all()

    return z


class SliceData:

    def __init__(self, sample):

        self.sample = sample

        folder = BASE / sample
        row = MANIFEST.loc[sample]

        with np.load(
            folder / "rna_assets.npz",
            allow_pickle=False
        ) as f:

            self.ids = f["barcode"].astype(str)

        self.n = len(self.ids)

        assert len(set(self.ids)) == self.n

        rna = aligned_embedding(
            ROOT / row.scgpt_path,
            self.ids
        )

        local = aligned_embedding(
            ROOT / row.local_path,
            self.ids
        )

        context = aligned_embedding(
            ROOT / row.context_path,
            self.ids
        )

        assert rna.shape == (
            self.n, 512
        )

        assert local.shape == (
            self.n, 3, 1024
        )

        assert context.shape == (
            self.n, 2, 1024
        )

        self.views = [

            rna,

            local[:, 0].copy(),
            local[:, 1].copy(),
            local[:, 2].copy(),

            context[:, 0].copy(),
            context[:, 1].copy()
        ]

        As = sp.load_npz(
            folder / "spatial_graph.npz"
        ).tocsr()

        Ae = sp.load_npz(
            folder / "expression_graph.npz"
        ).tocsr()

        assert As.shape == Ae.shape == (
            self.n, self.n
        )

        As.setdiag(0)
        Ae.setdiag(0)

        As.eliminate_zeros()
        Ae.eliminate_zeros()

        As.data[:] = 1
        Ae.data[:] = 1

        assert (As != As.T).nnz == 0
        assert (Ae != Ae.T).nnz == 0

        # Edge relation types:
        # 0 = self-loop
        # 1 = spatial only
        # 2 = expression only
        # 3 = both graphs

        A = (
            As + 2 * Ae
        ).tocoo()

        diag = np.arange(
            self.n,
            dtype=np.int64
        )

        self.src = np.concatenate([
            A.col.astype(np.int64),
            diag
        ])

        self.dst = np.concatenate([
            A.row.astype(np.int64),
            diag
        ])

        self.edge_type = np.concatenate([
            A.data.astype(np.int64),
            np.zeros(self.n, dtype=np.int64)
        ])

        assert np.isin(
            self.edge_type, [0, 1, 2, 3]
        ).all()

        print(
            sample,
            "N =", self.n,
            "Edges =", len(self.src),
            flush=True
        )

    def graph(self, use_graph=True):

        if not use_graph:

            diag = torch.arange(
                self.n,
                device=DEVICE
            )

            return (
                diag,
                diag,
                torch.zeros_like(diag)
            )

        return tuple(

            torch.as_tensor(
                x,
                dtype=torch.long,
                device=DEVICE
            )

            for x in [
                self.src,
                self.dst,
                self.edge_type
            ]
        )


DATA = {
    sample: SliceData(sample)
    for sample in SAMPLES
}


# ==========================================
# 3. Training-only normalization
# ==========================================

def fit_normalizer(samples):

    means = []
    stds = []

    for j, dim in enumerate(INPUT_DIMS):

        count = 0

        total = np.zeros(
            dim, dtype=np.float64
        )

        squared = np.zeros(
            dim, dtype=np.float64
        )

        for sample in samples:

            x = DATA[sample].views[j].astype(
                np.float64
            )

            count += len(x)

            total += x.sum(axis=0)

            squared += (
                x * x
            ).sum(axis=0)

        mean = total / count

        var = np.maximum(
            squared / count - mean**2,
            0
        )

        std = np.sqrt(var)

        std[std < 1e-5] = 1.0

        means.append(
            mean.astype(np.float32)
        )

        stds.append(
            std.astype(np.float32)
        )

    return means, stds


def normalized_views(data, norm):

    means, stds = norm

    views = []

    for j, x in enumerate(data.views):

        z = np.clip(
            (x - means[j]) / stds[j],
            -8.0,
            8.0
        )

        views.append(

            torch.as_tensor(
                z,
                dtype=torch.float32,
                device=DEVICE
            )
        )

    return views


# ==========================================
# 4. Cross-modal attention
# ==========================================

class ModalFusion(nn.Module):

    def __init__(self, dim, heads):

        super().__init__()

        self.projections = nn.ModuleList([

            nn.Sequential(
                nn.Linear(input_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU()
            )

            for input_dim in INPUT_DIMS
        ])

        self.modality_embedding = nn.Parameter(
            torch.randn(M, dim) * 0.02
        )

        self.mask_token = nn.Parameter(
            torch.randn(M, dim) * 0.02
        )

        self.query = nn.Parameter(
            torch.randn(1, 1, dim) * 0.02
        )

        self.attention = nn.MultiheadAttention(
            dim,
            heads,
            dropout=0.0,
            batch_first=True
        )

        self.norm = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(

            nn.LayerNorm(dim),

            nn.Linear(dim, dim * 2),
            nn.GELU(),

            nn.Linear(dim * 2, dim)
        )

    def forward(self, views, mask):

        tokens = torch.stack([

            projection(x)

            for projection, x in zip(
                self.projections, views
            )

        ], dim=1)

        tokens = torch.where(

            mask.unsqueeze(-1),

            self.mask_token.unsqueeze(0),

            tokens
        )

        tokens = (
            tokens
            + self.modality_embedding.unsqueeze(0)
        )

        n = tokens.shape[0]

        query = self.query.expand(
            n, -1, -1
        )

        x, _ = self.attention(

            query,

            tokens,

            tokens,

            need_weights=False
        )

        x = self.norm(
            x[:, 0] + tokens.mean(dim=1)
        )

        return x + self.ffn(x)


# ==========================================
# 5. Sparse multi-head graph attention
# ==========================================

class SparseGraphAttention(nn.Module):

    def __init__(self, dim, heads):

        super().__init__()

        self.heads = heads
        self.dk = dim // heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        self.edge_bias = nn.Embedding(
            4, heads
        )

        nn.init.zeros_(
            self.edge_bias.weight
        )

        self.output = nn.Linear(dim, dim)

    def forward(self, x, graph):

        src, dst, edge_type = graph

        n, d = x.shape

        q = self.q(x).reshape(
            n, self.heads, self.dk
        )

        k = self.k(x).reshape(
            n, self.heads, self.dk
        )

        v = self.v(x).reshape(
            n, self.heads, self.dk
        )

        scores = (

            (q[dst] * k[src]).sum(dim=-1)

            / self.dk**0.5

            + self.edge_bias(edge_type)
        )

        index = dst[:, None].expand(
            -1, self.heads
        )

        maximum = torch.full(

            (n, self.heads),

            -torch.inf,

            device=x.device,

            dtype=scores.dtype
        )

        maximum.scatter_reduce_(

            0,
            index,
            scores.detach(),

            reduce="amax",
            include_self=True
        )

        exp = torch.exp(
            scores - maximum[dst]
        )

        denom = torch.zeros_like(maximum)

        denom.scatter_add_(
            0, index, exp
        )

        attention = exp / (
            denom[dst] + 1e-12
        )

        messages = (
            v[src] * attention.unsqueeze(-1)
        )

        aggregate = torch.zeros(

            n,
            self.heads,
            self.dk,

            device=x.device,

            dtype=x.dtype
        )

        aggregate.index_add_(
            0, dst, messages
        )

        return self.output(
            aggregate.reshape(n, d)
        )


# ==========================================
# 6. Residual graph transformer block
# ==========================================

class GraphBlock(nn.Module):

    def __init__(self, dim, heads):

        super().__init__()

        self.norm1 = nn.LayerNorm(dim)

        self.attn = SparseGraphAttention(
            dim, heads
        )

        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(

            nn.Linear(dim, 2 * dim),

            nn.GELU(),

            nn.Linear(2 * dim, dim)
        )

    def forward(self, x, graph):

        x = x + 0.5 * self.attn(
            self.norm1(x),
            graph
        )

        x = x + 0.5 * self.ffn(
            self.norm2(x)
        )

        return x


# ==========================================
# 7. Three controlled architectures
# ==========================================

class TissueModel(nn.Module):

    def __init__(self, name):

        super().__init__()

        self.name = name

        d = args.dim

        self.use_graph = (
            name != "FusionTransformer"
        )

        self.shared = (
            name == "GraphLoop"
        )

        self.fusion = ModalFusion(
            d, args.heads
        )

        blocks = (
            1 if self.shared
            else args.loops
        )

        self.blocks = nn.ModuleList([

            GraphBlock(d, args.heads)

            for _ in range(blocks)
        ])

        self.final_norm = nn.LayerNorm(d)

        self.decoders = nn.ModuleList([

            nn.Sequential(

                nn.Linear(d, d * 2),
                nn.GELU(),

                nn.Linear(d * 2, input_dim)
            )

            for input_dim in INPUT_DIMS
        ])

    def encode(
        self, views, mask, graph,
        track=False
    ):

        x = self.fusion(
            views, mask
        )

        changes = []

        for t in range(args.loops):

            block = (
                self.blocks[0]
                if self.shared
                else self.blocks[t]
            )

            old = x

            x = block(x, graph)

            if track:

                delta = (

                    (x - old)
                    .square()
                    .mean(dim=-1)
                    .sqrt()
                )

                changes.append(
                    delta.detach()
                )

        return (
            self.final_norm(x),
            changes
        )

    def decode(self, z):

        return [
            head(z)
            for head in self.decoders
        ]


# ==========================================
# 8. Masked multimodal learning
# ==========================================

def random_mask(n, generator):

    mask = torch.rand(

        n, M,

        generator=generator,

        device=DEVICE

    ) < 0.35

    rows = torch.arange(
        n,
        device=DEVICE
    )

    choices = torch.randint(

        M,

        (n,),

        generator=generator,

        device=DEVICE
    )

    # Every spot has at least one
    # masked and one visible view.

    empty = ~mask.any(dim=1)

    mask[
        rows[empty],
        choices[empty]
    ] = True

    full = mask.all(dim=1)

    mask[
        rows[full],
        choices[full]
    ] = False

    return mask


def reconstruction_loss(
    targets, predictions, mask
):

    losses = []

    for j, (target, pred) in enumerate(
        zip(targets, predictions)
    ):

        active = mask[:, j]

        if active.any():

            loss = F.mse_loss(
                pred[active],
                target[active]
            )

        else:

            loss = pred.sum() * 0.0

        losses.append(loss)

    rna = losses[0]

    he = torch.stack(
        losses[1:]
    ).mean()

    return rna + he, rna, he


# ==========================================
# 9. Anti-collapse regularization
# ==========================================

def variance_covariance(z):

    centered = z - z.mean(
        dim=0,
        keepdim=True
    )

    std = torch.sqrt(

        centered.square().mean(dim=0)

        + 1e-4
    )

    variance = F.relu(
        0.5 - std
    ).mean()

    cov = (

        centered.T @ centered

        / max(len(z) - 1, 1)
    )

    off_diagonal = cov - torch.diag(
        torch.diagonal(cov)
    )

    covariance = (

        off_diagonal.square().sum()

        / z.shape[1]
    )

    return variance, covariance


def objective(
    model, views, graph, generator
):

    n = views[0].shape[0]

    m1 = random_mask(n, generator)
    m2 = random_mask(n, generator)

    z1, _ = model.encode(
        views, m1, graph
    )

    z2, _ = model.encode(
        views, m2, graph
    )

    rec1, rna1, he1 = reconstruction_loss(

        views,
        model.decode(z1),
        m1
    )

    rec2, rna2, he2 = reconstruction_loss(

        views,
        model.decode(z2),
        m2
    )

    reconstruction = (
        rec1 + rec2
    ) / 2

    invariance = F.mse_loss(
        z1, z2
    )

    var1, cov1 = variance_covariance(z1)
    var2, cov2 = variance_covariance(z2)

    variance = (var1 + var2) / 2
    covariance = (cov1 + cov2) / 2

    loss = (

        reconstruction

        + 0.10 * invariance

        + 0.10 * variance

        + 0.01 * covariance
    )

    metrics = {

        "loss": loss.detach().item(),

        "rna_loss":
            ((rna1 + rna2) / 2).detach().item(),

        "he_loss":
            ((he1 + he2) / 2).detach().item(),

        "invariance":
            invariance.detach().item(),

        "variance":
            variance.detach().item(),

        "covariance":
            covariance.detach().item()
    }

    return loss, metrics


# ==========================================
# 10. Training loop
# ==========================================

TRAIN_LOG = []
RESULTS = []
DYNAMICS = []


def train(
    model,
    samples,
    norm,
    seed,
    epochs,
    tag,
    lr
):

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=lr,

        weight_decay=1e-4
    )

    total_steps = epochs * len(samples)

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(

            optimizer,

            T_max=max(total_steps, 1),

            eta_min=lr * 0.05
        )
    )

    rng = np.random.default_rng(seed)

    generator = torch.Generator(
        device=DEVICE
    )

    generator.manual_seed(
        seed + 27000
    )

    for epoch in range(epochs):

        model.train()

        order = rng.permutation(
            samples
        )

        records = []

        for sample in order:

            data = DATA[str(sample)]

            views = normalized_views(
                data, norm
            )

            graph = data.graph(
                model.use_graph
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss, metrics = objective(

                model,

                views,

                graph,

                generator
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    f"Non-finite loss: {tag}"
                )

            loss.backward()

            grad = nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0
            )

            if not torch.isfinite(grad):

                raise RuntimeError(
                    f"Non-finite gradients: {tag}"
                )

            optimizer.step()
            scheduler.step()

            records.append(metrics)

            del views, graph, loss

        mean = pd.DataFrame(
            records
        ).mean().to_dict()

        mean.update({

            "tag": tag,

            "seed": seed,

            "epoch": epoch + 1,

            "lr":
                optimizer.param_groups[0]["lr"]
        })

        TRAIN_LOG.append(mean)

        if epoch == 0 or (epoch + 1) % 10 == 0:

            print(

                tag,

                f"Epoch={epoch+1:03d}",

                f"Loss={mean['loss']:.5f}",

                f"RNA={mean['rna_loss']:.5f}",

                f"HE={mean['he_loss']:.5f}",

                f"VAR={mean['variance']:.5f}",

                flush=True
            )

    model.eval()


# ==========================================
# 11. Embedding and effective rank
# ==========================================

@torch.inference_mode()
def infer(model, sample, norm):

    data = DATA[sample]

    views = normalized_views(
        data, norm
    )

    graph = data.graph(
        model.use_graph
    )

    mask = torch.zeros(

        data.n, M,

        dtype=torch.bool,

        device=DEVICE
    )

    model.eval()

    z, changes = model.encode(

        views,
        mask,
        graph,

        track=True
    )

    return (

        z.cpu().numpy(),

        torch.stack(changes)
        .cpu().numpy()
    )


def effective_rank(z):

    x = z.astype(np.float64)

    x = x - x.mean(
        axis=0,
        keepdims=True
    )

    s = np.linalg.svd(
        x,
        compute_uv=False
    )

    energy = s**2

    total = energy.sum()

    if total < 1e-12:
        return 0.0

    p = energy / total

    p = p[p > 0]

    return float(
        np.exp(
            -(p * np.log(p)).sum()
        )
    )


# ==========================================
# 12. Same GMM backend as E26
# ==========================================

def cluster(z, k, seed):

    assert np.isfinite(z).all()

    d = min(
        32, z.shape[1], len(z) - 1
    )

    x = PCA(

        n_components=d,

        svd_solver="randomized",

        random_state=seed

    ).fit_transform(z)

    x = x / max(

        float(
            np.sqrt(np.mean(x**2))
        ),

        1e-8
    )

    gmm = GaussianMixture(

        n_components=k,

        covariance_type="tied",

        reg_covar=1e-3,

        n_init=10,

        max_iter=300,

        random_state=seed

    ).fit(x)

    posterior = gmm.predict_proba(x)

    return posterior.argmax(1), posterior


# ==========================================
# 13. Label-based audit only
# ==========================================

def evaluate(
    model,
    sample,
    norm,
    seed,
    tag,
    phase
):

    z, changes = infer(
        model, sample, norm
    )

    data = DATA[sample]

    # Labels are loaded only here.
    # They are never passed to training.

    with np.load(

        BASE / sample / "rna_assets.npz",

        allow_pickle=False

    ) as f:

        labels = f["labels"].astype(str)
        valid = f["valid"].astype(bool)

    classes = np.unique(
        labels[valid]
    )

    k = len(classes)

    if k < 2:
        return

    pred, posterior = cluster(
        z, k, seed
    )

    y = labels[valid]
    p = pred[valid]

    table = np.zeros(
        (k, k),
        dtype=np.int64
    )

    for i, c in enumerate(classes):

        for j in range(k):

            table[i, j] = (
                (y == c) & (p == j)
            ).sum()

    rows, cols = linear_sum_assignment(
        -table
    )

    f1s = []
    recalls = []

    for i, j in zip(rows, cols):

        tp = table[i, j]

        recall = tp / max(
            table[i].sum(), 1
        )

        precision = tp / max(
            table[:, j].sum(), 1
        )

        recalls.append(recall)

        f1s.append(

            2 * precision * recall

            / max(
                precision + recall,
                1e-12
            )
        )

    baseline = pd.read_csv(

        BASE / sample / "metrics.csv"
    )

    baseline = baseline[
        baseline.seed == seed
    ]

    old = dict(zip(
        baseline.method,
        baseline.ARI
    ))

    ari = adjusted_rand_score(y, p)

    record = {

        "tag": tag,

        "phase": phase,

        "sample": sample,

        "model": model.name,

        "seed": seed,

        "K": k,

        "N": data.n,

        "ARI": ari,

        "NMI":
            normalized_mutual_info_score(y, p),

        "AMI":
            adjusted_mutual_info_score(y, p),

        "macro_F1": np.mean(f1s),

        "macro_recall": np.mean(recalls),

        "effective_rank":
            effective_rank(z),

        "parameters": sum(
            p.numel()
            for p in model.parameters()
        ),

        "E26_fusion":
            old.get("HE_HVGSpectral", np.nan),

        "E26_HE_All":
            old.get("HE_All", np.nan),

        "delta_vs_fusion":

            ari - old.get(
                "HE_HVGSpectral", np.nan
            )
    }

    RESULTS.append(record)

    for step in range(len(changes)):

        DYNAMICS.append({

            "tag": tag,

            "phase": phase,

            "sample": sample,

            "model": model.name,

            "seed": seed,

            "step": step + 1,

            "mean_update":
                float(changes[step].mean()),

            "median_update":
                float(np.median(changes[step]))
        })

    np.savez_compressed(

        OUT / f"{tag}__{sample}.npz",

        barcode=data.ids,

        embedding=z,

        cluster=pred,

        posterior=posterior,

        loop_updates=changes
    )

    print(

        "EVAL",

        sample,

        model.name,

        phase,

        f"ARI={record['ARI']:.5f}",

        f"NMI={record['NMI']:.5f}",

        f"Rank={record['effective_rank']:.2f}",

        flush=True
    )


# ==========================================
# 14. Save all results
# ==========================================

def flush_results():

    pd.DataFrame(
        TRAIN_LOG
    ).to_csv(

        OUT / "training.csv",
        index=False
    )

    pd.DataFrame(
        RESULTS
    ).to_csv(

        OUT / "metrics.csv",
        index=False
    )

    pd.DataFrame(
        DYNAMICS
    ).to_csv(

        OUT / "dynamics.csv",
        index=False
    )


def save_model(model, norm, tag):

    means, stds = norm

    torch.save({

        "state_dict":
            model.state_dict(),

        "model":
            model.name,

        "config":
            vars(args),

        "view_names":
            VIEW_NAMES,

        "normalizer_mean": [
            torch.from_numpy(x)
            for x in means
        ],

        "normalizer_std": [
            torch.from_numpy(x)
            for x in stds
        ]

    }, OUT / f"{tag}.pt")


# ==========================================
# 15. Training protocols
# ==========================================

def run(
    name,
    train_samples,
    test_samples,
    seed,
    tag
):

    seed_everything(seed)

    norm = fit_normalizer(
        train_samples
    )

    model = TissueModel(
        name
    ).to(DEVICE)

    print(

        "\n===== TRAINING =====",

        tag,

        "\nTrain:", train_samples,

        "\nTest:", test_samples,

        "\nParameters:",

        sum(
            p.numel()
            for p in model.parameters()
        ),

        flush=True
    )

    train(

        model,

        train_samples,

        norm,

        seed,

        args.epochs,

        tag,

        args.lr
    )

    phase = {

        "local": "local",

        "joint": "joint",

        "transfer": "transfer"

    }[args.mode]

    for sample in test_samples:

        evaluate(

            model,

            sample,

            norm,

            seed,

            tag,

            phase
        )

    save_model(
        model, norm, tag
    )

    # Independent adaptation per target.
    # Every target starts from the same
    # pretrained source model.

    if (
        args.mode == "transfer"
        and args.adapt_epochs > 0
    ):

        pretrained = {

            k: v.detach().cpu().clone()

            for k, v in model.state_dict().items()
        }

        for sample in test_samples:

            model.load_state_dict(
                pretrained
            )

            adapt_tag = (
                tag + "_adapt_" + sample
            )

            train(

                model,

                [sample],

                norm,

                seed,

                args.adapt_epochs,

                adapt_tag,

                args.lr * 0.3
            )

            evaluate(

                model,

                sample,

                norm,

                seed,

                adapt_tag,

                "adapt"
            )

            save_model(
                model, norm, adapt_tag
            )

    flush_results()

    del model

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()


# ==========================================

from scipy.special import logsumexp
from scipy.linalg import solve_triangular

CHECKPOINT = Path(args.checkpoint_dir)

assert CHECKPOINT.exists()

AUDIT = []


# ==========================================
# 1. Shared GMM configuration
# ==========================================

def fit_tied_gmm(x, k, seed):

    return GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(x)


def rms(x):

    return max(
        float(np.sqrt(np.mean(x**2))),
        1e-8
    )


# ==========================================
# 2. Exact marginalized Gaussian posterior
# ==========================================

def marginal_posterior(x, means, cov, weights):

    d = x.shape[1]

    L = np.linalg.cholesky(cov)

    logdet = 2 * np.log(
        np.diag(L)
    ).sum()

    logp = []

    for mu, weight in zip(means, weights):

        diff = (x - mu).T

        whitened = solve_triangular(
            L,
            diff,
            lower=True
        )

        mahal = (
            whitened**2
        ).sum(axis=0)

        logp.append(

            np.log(max(weight, 1e-30))

            - 0.5 * (
                d * np.log(2*np.pi)
                + logdet
                + mahal
            )
        )

    logp = np.stack(logp, axis=1)

    return np.exp(
        logp - logsumexp(
            logp, axis=1, keepdims=True
        )
    )


def posterior_kl(p, q):

    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)

    return float(
        (p * (np.log(p)-np.log(q)))
        .sum(axis=1).mean()
    )


# ==========================================
# 3. Extract all propagation stages
# ==========================================

@torch.inference_mode()
def extract_stages(model, sample, norm):

    data = DATA[sample]

    views = normalized_views(data, norm)

    graph = data.graph(model.use_graph)

    mask = torch.zeros(
        data.n, M,
        dtype=torch.bool,
        device=DEVICE
    )

    model.eval()

    x = model.fusion(views, mask)

    states = [x]

    for t in range(args.loops):

        block = (
            model.blocks[0]
            if model.shared
            else model.blocks[t]
        )

        x = block(x, graph)

        states.append(x)

    return [
        model.final_norm(x).cpu().numpy()
        for x in states
    ]


# ==========================================
# 4. Biological evaluation only
# ==========================================

def score(q, labels, valid):

    pred = q.argmax(axis=1)

    return (
        adjusted_rand_score(
            labels[valid], pred[valid]
        ),
        normalized_mutual_info_score(
            labels[valid], pred[valid]
        )
    )


def between_class_energy(x, labels, valid):

    z = x[valid]
    y = labels[valid]

    center = z.mean(axis=0)

    energy = np.zeros(
        z.shape[1],
        dtype=np.float64
    )

    for c in np.unique(y):

        group = z[y == c]

        energy += len(group) * (
            group.mean(axis=0) - center
        )**2

    return energy


# ==========================================
# 5. Controlled dimension sweep
# ==========================================

def audit_dimension(
    z, sample, name, step, seed,
    labels, valid, tag
):

    k = len(np.unique(labels[valid]))

    if k < 2:
        return

    centered = z - z.mean(axis=0)

    full_rms = rms(centered)

    full = centered / full_rms

    # Original full-dimensional GMM.

    teacher = fit_tied_gmm(
        full, k, seed
    )

    q_full = teacher.predict_proba(full)

    full_ari, full_nmi = score(
        q_full, labels, valid
    )

    # One nested, orthogonal PCA basis.
    # All dimensions share this basis.

    pca = PCA(
        n_components=full.shape[1],
        svd_solver="full"
    )

    pc = pca.fit_transform(
        full.astype(np.float64)
    )

    U = pca.components_

    means = (
        teacher.means_ - pca.mean_
    ) @ U.T

    covariance = (
        U @ teacher.covariances_ @ U.T
    )

    covariance = (
        covariance + covariance.T
    ) / 2

    weights = teacher.weights_

    # Full-dimensional rotation must preserve
    # the original posterior.

    q_check = marginal_posterior(
        pc, means, covariance, weights
    )

    parity = np.max(
        np.abs(q_check - q_full)
    )

    assert parity < 5e-4, (
        sample, step, parity
    )

    print(
        "\n", sample, name,
        "stage =", step,
        "Full ARI =", round(full_ari, 5),
        "Rotation error =", parity,
        flush=True
    )

    between = between_class_energy(
        pc, labels, valid
    )

    dimensions = sorted({
        min(d, pc.shape[1])
        for d in args.dims
        if d > 0
    } | {pc.shape[1]})

    posteriors = []

    for d in dimensions:

        x = pc[:, :d]

        q_marginal = marginal_posterior(
            x,
            means[:, :d],
            covariance[:d, :d],
            weights
        )

        if d == pc.shape[1]:

            q_refit = q_full.copy()
            q_rescaled = q_full.copy()

        else:

            # Refit with common full-space scale.

            q_refit = fit_tied_gmm(
                x, k, seed
            ).predict_proba(x)

            # Refit after dimension-specific RMS.
            # This changes effective regularization.

            xr = x / rms(x)

            q_rescaled = fit_tied_gmm(
                xr, k, seed
            ).predict_proba(xr)

        marginal_ari, marginal_nmi = score(
            q_marginal, labels, valid
        )

        refit_ari, refit_nmi = score(
            q_refit, labels, valid
        )

        rescaled_ari, rescaled_nmi = score(
            q_rescaled, labels, valid
        )

        row = {

            "sample": sample,
            "model": name,
            "step": step,
            "seed": seed,
            "dim": d,

            "full_ARI": full_ari,
            "full_NMI": full_nmi,

            "marginal_ARI": marginal_ari,
            "marginal_NMI": marginal_nmi,

            "refit_ARI": refit_ari,
            "refit_NMI": refit_nmi,

            "rescaled_ARI": rescaled_ari,
            "rescaled_NMI": rescaled_nmi,

            "posterior_KL": posterior_kl(
                q_full, q_marginal
            ),

            "posterior_agreement": float(
                (
                    q_full.argmax(1)
                    == q_marginal.argmax(1)
                ).mean()
            ),

            "variance_retained": float(
                pca.explained_variance_ratio_[:d]
                .sum()
            ),

            "between_energy_retained": float(
                between[:d].sum()
                / max(between.sum(), 1e-12)
            )
        }

        AUDIT.append(row)
        posteriors.append(q_marginal)

        print(

            f"d={d:3d}",

            f"Marginal={marginal_ari:.4f}",

            f"Refit={refit_ari:.4f}",

            f"Rescaled={rescaled_ari:.4f}",

            f"KL={row['posterior_KL']:.5f}",

            flush=True
        )

    # Save the complete nested posterior family
    # for subsequent spot-wise dimension learning.

    np.savez_compressed(

        OUT / (
            f"{tag}__{sample}_stage{step}.npz"
        ),

        barcode=DATA[sample].ids,

        latent=pc,

        means=means,

        covariance=covariance,

        weights=weights,

        dims=np.asarray(dimensions),

        posterior_full=q_full,

        posterior_by_dim=np.stack(posteriors),

        pca_components=U,

        pca_mean=pca.mean_,

        original_center=z.mean(axis=0),

        original_rms=full_rms
    )

    pd.DataFrame(AUDIT).to_csv(
        OUT / "dimension_audit.csv",
        index=False
    )


# ==========================================
# 6. Main experiment
# ==========================================

with threadpool_limits(limits=args.threads):

    for seed in args.seeds:

        for name in args.models:

            for sample in SAMPLES:

                if args.mode == "joint":

                    tag = f"{name}_joint_{seed}"

                elif args.mode == "local":

                    tag = f"{name}_{sample}_{seed}"

                else:

                    raise ValueError(args.mode)

                path = CHECKPOINT / f"{tag}.pt"

                ckpt = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                )

                for key in [
                    "dim", "heads", "loops"
                ]:

                    assert (
                        ckpt["config"][key]
                        == getattr(args, key)
                    )

                model = TissueModel(name).to(DEVICE)

                model.load_state_dict(
                    ckpt["state_dict"],
                    strict=True
                )

                norm = (
                    [
                        x.numpy()
                        for x in ckpt["normalizer_mean"]
                    ],
                    [
                        x.numpy()
                        for x in ckpt["normalizer_std"]
                    ]
                )

                with np.load(
                    BASE / sample / "rna_assets.npz",
                    allow_pickle=False
                ) as f:

                    labels = f["labels"].astype(str)
                    valid = f["valid"].astype(bool)

                states = extract_stages(
                    model, sample, norm
                )

                for step, z in enumerate(states):

                    audit_dimension(
                        z, sample, name, step,
                        seed, labels, valid, tag
                    )

                del model


# ==========================================
# 7. Final summaries
# ==========================================

df = pd.DataFrame(AUDIT)

df.to_csv(
    OUT / "dimension_audit.csv",
    index=False
)

columns = [
    "full_ARI",
    "marginal_ARI",
    "refit_ARI",
    "rescaled_ARI",
    "posterior_KL",
    "posterior_agreement",
    "variance_retained",
    "between_energy_retained"
]

print("\n===== E30 M16 DIMENSION RESPONSE =====")

print(
    df[df["sample"] == "M16"]
    .groupby(["model","step","dim"])[columns]
    .mean().round(4).to_string()
)

print("\n===== E30 ALL-SLICE DIMENSION RESPONSE =====")

print(
    df.groupby(
        ["model","step","dim"]
    )[columns].mean().round(4).to_string()
)

print("\nFinished:", OUT)

