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

parser.add_argument(
    "--policies", nargs="+",
    default=["Fixed128", "Fixed64", "Random64", "Adaptive64"]
)
parser.add_argument("--deep-weight", type=float, default=0.5)
parser.add_argument("--utility-weight", type=float, default=0.2)
args = parser.parse_args()
assert args.dim == 128
assert 0 <= args.deep_weight <= 1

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
    ROOT / "results/E33_utility_loop"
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

# ==========================================
# 1. Spot-wise capacity learning
# ==========================================

BaseTissueModel = TissueModel

WIDTH_RECORDS = []


class CapacityLoop(BaseTissueModel):

    def __init__(self, policy):

        super().__init__("GraphLoop")

        assert policy in [
            "Fixed128",
            "Fixed64",
            "Random64",
            "Adaptive64"
        ]

        self.name = policy
        self.policy = policy

        self.eval_policy = None

        self.router = nn.Sequential(

            nn.LayerNorm(128),

            nn.Linear(128, 64),

            nn.GELU(),

            nn.Linear(64, 1)
        )

        self.seed = torch.initial_seed()

        self.route_rng = torch.Generator(
            device=DEVICE
        )

        self.route_rng.manual_seed(
            self.seed + 32000
        )

        self.register_buffer(
            "coordinates",
            torch.arange(128)
        )

    def hard_assignment(self, score):

        n = len(score)
        count = n // 2

        idx = torch.topk(
            score.detach(),
            count
        ).indices

        high = torch.zeros_like(score)

        high[idx] = 1.0

        return high

    def random_assignment(self, n, rng):

        high = torch.zeros(
            n,
            device=DEVICE
        )

        idx = torch.randperm(
            n,
            generator=rng,
            device=DEVICE
        )[:n // 2]

        high[idx] = 1.0

        return high

    def capacity_mask(
        self,
        state,
        rng,
        fixed_assignment=None
    ):

        n = len(state)

        policy = (
            self.eval_policy
            or self.policy
        )

        axis = self.coordinates

        if policy in ["Fixed128", "Fixed64"]:

            width = (
                128
                if policy == "Fixed128"
                else 64
            )

            return (
                axis[None, :] < width
            ).to(state.dtype).expand(n, -1)

        if policy == "Random64":

            high = (
                fixed_assignment
                if fixed_assignment is not None
                else self.random_assignment(n, rng)
            )

        else:

            score = self.router(
                state
            ).squeeze(-1)

            hard = self.hard_assignment(
                score
            )

            if policy == "Shuffle":

                perm = torch.randperm(
                    n,
                    generator=rng,
                    device=DEVICE
                )

                high = hard[perm]

            elif self.training:

                # Exact hard budget in forward.
                # Continuous surrogate in backward.

                detached = score.detach()

                sorted_score = torch.sort(
                    detached,
                    descending=True
                ).values

                count = n // 2

                threshold = (

                    sorted_score[count - 1]
                    + sorted_score[count]

                ) / 2

                scale = detached.std(
                    unbiased=False
                ).clamp_min(0.05)

                soft = torch.sigmoid(

                    (score - threshold)
                    / (0.5 * scale)
                )

                high = (
                    hard
                    + soft
                    - soft.detach()
                )

            else:

                high = hard

        low = (
            axis < 32
        ).to(state.dtype)

        extra = (

            (axis >= 32)
            & (axis < 96)

        ).to(state.dtype)

        mask = (

            low[None, :]

            + high[:, None]
            * extra[None, :]
        )

        return mask


    # ======================================
    # 2. Active-coordinate normalization
    # ======================================

    def read_state(self, x, mask):

        count = mask.sum(
            dim=1,
            keepdim=True
        ).clamp_min(1)

        mean = (

            (x * mask).sum(
                dim=1,
                keepdim=True
            )

            / count
        )

        centered = (
            x - mean
        ) * mask

        variance = (

            centered.square().sum(
                dim=1,
                keepdim=True
            )

            / count
        )

        z = centered * torch.rsqrt(

            variance + self.final_norm.eps
        )

        z = (

            z * self.final_norm.weight

            + self.final_norm.bias
        )

        return z * mask


    # ======================================
    # 3. Dynamic graph trajectory
    # ======================================

    def trajectory(
        self,
        views,
        modality_mask,
        graph,
        rng,
        random_plan=None
    ):

        x = self.fusion(
            views,
            modality_mask
        )

        states = []
        widths = []
        updates = []

        # Initial fusion capacity.

        assignment = (

            random_plan[0]
            if random_plan is not None
            else None
        )

        mask = self.capacity_mask(
            x,
            rng,
            assignment
        )

        x = x * mask

        states.append(
            self.read_state(x, mask)
        )

        widths.append(
            mask.detach().sum(1)
        )

        # Every loop chooses capacity
        # using the previous active state.

        for t in range(args.loops):

            old = x

            assignment = (

                random_plan[t + 1]
                if random_plan is not None
                else None
            )

            next_mask = self.capacity_mask(
                old,
                rng,
                assignment
            )

            candidate = self.blocks[0](
                old,
                graph
            )

            x = candidate * next_mask

            updates.append(

                (x - old)
                .square()
                .mean(dim=1)
                .sqrt()
                .detach()
            )

            states.append(

                self.read_state(
                    x, next_mask
                )
            )

            widths.append(
                next_mask.detach().sum(1)
            )

        return states, widths, updates


# Use the original E27 training protocol.

TissueModel = CapacityLoop


# ==========================================
# 4. Matched self-supervised objectives
# ==========================================

def stage_objective(
    model,
    views,
    z1,
    z2,
    m1,
    m2
):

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

    rec = (rec1 + rec2) / 2

    inv = F.mse_loss(
        z1, z2
    )

    # All policies share at least 32
    # active coordinates.
    # Avoid penalizing intentionally
    # inactive coordinates for zero variance.

    var1, cov1 = variance_covariance(
        z1[:, :32]
    )

    var2, cov2 = variance_covariance(
        z2[:, :32]
    )

    var = (var1 + var2) / 2
    cov = (cov1 + cov2) / 2

    loss = (

        rec

        + 0.10 * inv

        + 0.10 * var

        + 0.01 * cov
    )

    metrics = {

        "rna_loss":
            ((rna1 + rna2) / 2).detach().item(),

        "he_loss":
            ((he1 + he2) / 2).detach().item(),

        "invariance": inv.detach().item(),

        "variance": var.detach().item(),

        "covariance": cov.detach().item()
    }

    return loss, metrics


def objective(model, views, graph, generator):

    n = len(views[0])

    m1 = random_mask(n, generator)
    m2 = random_mask(n, generator)

    plan = None

    if model.policy == "Random64":

        # The two augmented views use
        # the same random capacity schedule.

        plan = [

            model.random_assignment(
                n,
                model.route_rng
            )

            for _ in range(args.loops + 1)
        ]

    states1, widths1, _ = model.trajectory(

        views,
        m1,
        graph,
        model.route_rng,
        plan
    )

    states2, widths2, _ = model.trajectory(

        views,
        m2,
        graph,
        model.route_rng,
        plan
    )

    final, metrics = stage_objective(

        model,
        views,
        states1[-1],
        states2[-1],
        m1,
        m2
    )

    deep = final.new_zeros(())

    if args.deep_weight > 0:

        intermediate = []

        for z1, z2 in zip(

            states1[:-1],
            states2[:-1]
        ):

            loss_t, _ = stage_objective(

                model,
                views,
                z1,
                z2,
                m1,
                m2
            )

            intermediate.append(loss_t)

        deep = torch.stack(
            intermediate
        ).mean()

    loss = (

        (1 - args.deep_weight) * final

        + args.deep_weight * deep
    )

    metrics.update({

        "loss": loss.detach().item(),

        "final_loss": final.detach().item(),

        "deep_loss": deep.detach().item(),

        "mean_width": torch.stack(
            widths1
        ).mean().item()
    })

    return loss, metrics


# ==========================================
# 5. Deterministic evaluation
# ==========================================

@torch.inference_mode()
def infer(model, sample, norm):

    data = DATA[sample]

    views = normalized_views(
        data, norm
    )

    graph = data.graph(True)

    modality_mask = torch.zeros(

        data.n, M,

        dtype=torch.bool,

        device=DEVICE
    )

    rng = torch.Generator(
        device=DEVICE
    )

    rng.manual_seed(
        model.seed + 90000
    )

    model.eval()

    states, widths, updates = (
        model.trajectory(

            views,
            modality_mask,
            graph,
            rng
        )
    )

    model.last_widths = (

        torch.stack(widths)

        .cpu().numpy()
    )

    model.last_states = [

        x.cpu().numpy()

        for x in states
    ]

    expected = (

        128.0
        if model.policy == "Fixed128"
        else 64.0
    )

    actual = model.last_widths.mean(
        axis=1
    )

    assert np.allclose(

        actual,
        expected,

        atol=32 / data.n + 1e-4
    ), actual

    return (

        model.last_states[-1],

        torch.stack(updates)
        .cpu().numpy()
    )


# ==========================================
# 6. Capacity audits
# ==========================================

base_evaluate = evaluate


def save_capacity_audit(
    model,
    sample,
    seed,
    tag,
    phase
):

    widths = model.last_widths

    with np.load(

        BASE / sample / "rna_assets.npz",

        allow_pickle=False

    ) as f:

        labels = f["labels"].astype(str)
        valid = f["valid"].astype(bool)

        umi = f["umi"]

    for t in range(len(widths)):

        for region in np.unique(
            labels[valid]
        ):

            select = (
                valid
                & (labels == region)
            )

            w = widths[t, select]

            WIDTH_RECORDS.append({

                "sample": sample,

                "model": model.name,

                "phase": phase,

                "seed": seed,

                "step": t,

                "region": region,

                "spots": select.sum(),

                "mean_width": w.mean(),

                "width_std": w.std(),

                "high_fraction":
                    (w >= 96).mean(),

                "mean_log_UMI":
                    np.log1p(
                        umi[select]
                    ).mean()
            })

    np.savez_compressed(

        OUT / f"{tag}__{sample}_capacity.npz",

        barcode=DATA[sample].ids,

        width_by_stage=widths,

        stage_embeddings=np.stack(
            model.last_states
        )
    )

    print(

        "CAPACITY",

        sample,

        model.name,

        widths.mean(1).round(4),

        flush=True
    )


def evaluate(
    model,
    sample,
    norm,
    seed,
    tag,
    phase
):

    base_evaluate(

        model,
        sample,
        norm,
        seed,
        tag,
        phase
    )

    save_capacity_audit(

        model,
        sample,
        seed,
        tag,
        phase
    )

    # Same learned encoder.
    # Shuffle the allocation at each stage
    # while preserving its exact histogram.

    if model.policy == "Adaptive64":

        old_name = model.name

        try:

            model.eval_policy = "Shuffle"

            model.name = ("AdaptiveShuffle" if old_name == "Adaptive64" else "UtilityShuffle")

            shuffle_tag = tag + "_shuffle"

            base_evaluate(

                model,
                sample,
                norm,
                seed,
                shuffle_tag,
                phase
            )

            save_capacity_audit(

                model,
                sample,
                seed,
                shuffle_tag,
                phase
            )

        finally:

            model.name = old_name

            model.eval_policy = None

    pd.DataFrame(
        WIDTH_RECORDS
    ).to_csv(

        OUT / "capacity_audit.csv",

        index=False
    )


# ==========================================


# ==========================================
# Counterfactual capacity utility
# ==========================================

class UtilityLoop(CapacityLoop):

    def __init__(self, policy):

        super().__init__(
            "Adaptive64"
            if policy == "Utility64"
            else policy
        )

        self.name = policy

        self.utility_enabled = (
            policy == "Utility64"
        )

        self.utility_cache = []

    def trajectory(
        self,
        views,
        modality_mask,
        graph,
        rng,
        random_plan=None
    ):

        if (
            not self.utility_enabled
            or not self.training
        ):

            return super().trajectory(
                views,
                modality_mask,
                graph,
                rng,
                random_plan
            )

        candidates = []
        scores = []

        def capture_candidate(
            module, inputs, output
        ):
            candidates.append(
                output.detach()
            )

        def capture_score(
            module, inputs, output
        ):
            scores.append(
                output.squeeze(-1)
            )

        handles = [

            self.fusion.register_forward_hook(
                capture_candidate
            ),

            self.blocks[0].register_forward_hook(
                capture_candidate
            ),

            self.router.register_forward_hook(
                capture_score
            )
        ]

        try:

            result = super().trajectory(

                views,
                modality_mask,
                graph,
                rng,
                random_plan
            )

        finally:

            for handle in handles:
                handle.remove()

        assert len(candidates) == args.loops + 1
        assert len(scores) == args.loops + 1

        self.utility_cache.append({

            "candidates": candidates,

            "scores": scores,

            "modality_mask": modality_mask,

            "widths": result[1]
        })

        return result


TissueModel = UtilityLoop

original_objective = objective


@torch.no_grad()
def spot_risk(
    model,
    state,
    views,
    modality_mask,
    width
):

    mask = (
        model.coordinates[None, :] < width
    ).to(state.dtype).expand(
        len(state), -1
    )

    z = model.read_state(
        state * mask,
        mask
    )

    predictions = model.decode(z)

    numerator = torch.zeros(
        len(state),
        device=state.device
    )

    denominator = torch.zeros_like(
        numerator
    )

    for j, (x, pred) in enumerate(
        zip(views, predictions)
    ):

        weight = (
            1.0 if j == 0
            else 0.2
        )

        active = (
            modality_mask[:, j]
            .to(state.dtype)
        )

        error = (
            x - pred
        ).square().mean(1)

        numerator += (
            weight * active * error
        )

        denominator += (
            weight * active
        )

    return numerator / denominator.clamp_min(
        1e-8
    )


@torch.no_grad()
def capacity_gain(
    model,
    state,
    views,
    modality_mask
):

    risk32 = spot_risk(
        model,
        state,
        views,
        modality_mask,
        32
    )

    risk96 = spot_risk(
        model,
        state,
        views,
        modality_mask,
        96
    )

    return risk32 - risk96


def objective(
    model, views, graph, generator
):

    model.utility_cache.clear()

    loss, metrics = original_objective(
        model, views, graph, generator
    )

    if not model.utility_enabled:

        metrics.update({
            "utility_loss": 0.0,
            "utility_gain": 0.0,
            "route_agreement": 0.0
        })

        return loss, metrics

    assert len(model.utility_cache) == 2

    first, second = model.utility_cache

    losses = []
    gains = []
    agreements = []

    for t in range(args.loops + 1):

        gain1 = capacity_gain(

            model,

            first["candidates"][t],

            views,

            first["modality_mask"]
        )

        gain2 = capacity_gain(

            model,

            second["candidates"][t],

            views,

            second["modality_mask"]
        )

        # Shared utility target from
        # two independently masked views.

        gain = (
            gain1 + gain2
        ) / 2

        target = model.hard_assignment(
            gain
        )

        score1 = first["scores"][t]
        score2 = second["scores"][t]

        route_loss = (

            F.binary_cross_entropy_with_logits(
                score1,
                target
            )

            + F.binary_cross_entropy_with_logits(
                score2,
                target
            )

        ) / 2

        losses.append(route_loss)

        gains.append(
            gain[target > 0.5].mean()
        )

        agreements.append(

            (
                first["widths"][t]
                == second["widths"][t]
            ).float().mean()
        )

    utility = torch.stack(
        losses
    ).mean()

    loss = (
        loss
        + args.utility_weight * utility
    )

    metrics.update({

        "loss":
            loss.detach().item(),

        "utility_loss":
            utility.detach().item(),

        "utility_gain":
            torch.stack(gains).mean().item(),

        "route_agreement":
            torch.stack(agreements).mean().item()
    })

    model.utility_cache.clear()

    return loss, metrics


# 7. Run controlled experiments
# ==========================================

assert set(args.policies) <= {
    "Utility64",

    "Fixed128",

    "Fixed64",

    "Random64",

    "Adaptive64"
}

assert args.mode in ["local", "joint"]

with threadpool_limits(
    limits=args.threads
):

    for seed in args.seeds:

        for policy in args.policies:

            if args.mode == "local":

                for sample in SAMPLES:

                    run(

                        policy,

                        [sample],

                        [sample],

                        seed,

                        f"{policy}_{sample}_{seed}"
                    )

            else:

                run(

                    policy,

                    SAMPLES,

                    SAMPLES,

                    seed,

                    f"{policy}_joint_{seed}"
                )


# ==========================================
# 8. Summary
# ==========================================

df = pd.DataFrame(RESULTS)

df.to_csv(
    OUT / "metrics.csv",
    index=False
)

slice_mean = df.groupby(

    ["sample", "model"]

)[["ARI", "NMI", "macro_F1"]].mean().reset_index()

table = slice_mean.pivot(

    index="sample",

    columns="model",

    values="ARI"
)

table.to_csv(
    OUT / "ARI_matrix.csv"
)

print("\n===== E32 SLICE ARI =====")

print(
    table.round(4).to_string()
)

summary = slice_mean.groupby(

    "model"

).agg(

    slices=("sample", "nunique"),

    ARI=("ARI", "mean"),

    ARI_slice_std=("ARI", "std"),

    NMI=("NMI", "mean"),

    macro_F1=("macro_F1", "mean")
)

print("\n===== E32 SUMMARY =====")

print(
    summary.round(5).to_string()
)

summary.to_csv(
    OUT / "summary.csv"
)

if "Adaptive64" in table.columns:

    for control in [
        "Fixed128",
        "Fixed64",
        "Random64",
        "AdaptiveShuffle"
    ]:

        if control not in table.columns:
            continue

        delta = (
            table["Adaptive64"]
            - table[control]
        ).dropna()

        print(

            "Adaptive64 vs", control,

            "MeanDelta =", round(delta.mean(), 5),

            "Wins =", int((delta > 0).sum()),

            "/", len(delta)
        )

print("\n===== E32 BIOLOGICAL CAPACITY =====")

cap = pd.DataFrame(WIDTH_RECORDS)

adaptive = cap[
    cap.model == "Adaptive64"
]

if len(adaptive):

    print(

        adaptive.groupby(

            ["sample", "region", "step"]

        ).mean_width.mean()

        .unstack("step")

        .round(2).to_string()
    )

print("\nFinished:", OUT)

