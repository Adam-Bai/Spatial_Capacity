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

parser.add_argument("--audit", nargs="+",
    default=["data", "transfer", "gradient"],
    choices=["data", "transfer", "gradient"])
parser.add_argument("--local-dir", default=
    "results/E27_graph_loop/local_20261127_122420_479404")
parser.add_argument("--joint-dir", default=
    "results/E27_graph_loop/joint_20261127_124610_118903")
parser.add_argument("--steps", nargs="+", type=int, default=[0, 3])
parser.add_argument("--pair-count", type=int, default=20000)
parser.add_argument("--gradient-repeats", type=int, default=3)
parser.add_argument("--patient-map", default=None)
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
    ROOT / "results/E34_task_audit"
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
# E34: Task heterogeneity audit
# ==========================================

from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


# ==========================================
# 1. Labels and metadata
# ==========================================

LABELS = {}
VALID = {}
PATIENT = {}

for sample in SAMPLES:

    with np.load(
        BASE / sample / "rna_assets.npz",
        allow_pickle=False
    ) as f:

        assert np.array_equal(
            DATA[sample].ids,
            f["barcode"].astype(str)
        )

        LABELS[sample] = f["labels"].astype(str)
        VALID[sample] = f["valid"].astype(bool)

    PATIENT[sample] = "UNKNOWN"


if args.patient_map:

    metadata = pd.read_csv(
        args.patient_map,
        dtype=str
    )

    assert {
        "sample", "patient_id"
    } <= set(metadata.columns)

    assert metadata.sample.is_unique

    for row in metadata.itertuples():

        if pd.notna(row.patient_id):
            PATIENT[row.sample] = row.patient_id


def patient_relation(source, target):

    if source == target:
        return "same_slice"

    a = PATIENT[source]
    b = PATIENT[target]

    if "UNKNOWN" in [a, b]:
        return "unknown"

    return (
        "same_patient"
        if a == b
        else "different_patient"
    )


# ==========================================
# 2. Balanced pair sampling
# ==========================================

def balanced_pairs(sample, seed=42):

    rng = np.random.default_rng(seed)

    labels = LABELS[sample]
    valid = VALID[sample]

    classes = np.unique(labels[valid])

    groups = [

        np.flatnonzero(
            valid & (labels == c)
        )

        for c in classes
    ]

    positive_groups = [
        g for g in groups
        if len(g) >= 2
    ]

    negative_groups = list(
        combinations(groups, 2)
    )

    assert positive_groups
    assert negative_groups

    ii = []
    jj = []
    yy = []

    m = int(np.ceil(
        args.pair_count / len(positive_groups)
    ))

    for g in positive_groups:

        a = rng.integers(
            0, len(g), size=m
        )

        b = (
            a + rng.integers(
                1, len(g), size=m
            )
        ) % len(g)

        ii.append(g[a])
        jj.append(g[b])
        yy.append(np.ones(m, dtype=int))

    m = int(np.ceil(
        args.pair_count / len(negative_groups)
    ))

    for a, b in negative_groups:

        ii.append(
            rng.choice(a, size=m, replace=True)
        )

        jj.append(
            rng.choice(b, size=m, replace=True)
        )

        yy.append(np.zeros(m, dtype=int))

    return (
        np.concatenate(ii),
        np.concatenate(jj),
        np.concatenate(yy)
    )


PAIRS = {
    sample: balanced_pairs(sample)
    for sample in SAMPLES
}


def unit_centered(x):

    x = np.asarray(
        x, dtype=np.float32
    )

    x = x - x.mean(
        axis=0, keepdims=True
    )

    return x / np.maximum(

        np.linalg.norm(
            x, axis=1, keepdims=True
        ),

        1e-8
    )


def pair_auc(x, sample):

    i, j, y = PAIRS[sample]

    z = unit_centered(x)

    scores = []

    # Chunked computation avoids allocating
    # very large pair-by-feature matrices.

    for start in range(0, len(i), 2048):

        stop = start + 2048

        a = z[i[start:stop]]
        b = z[j[start:stop]]

        scores.append(
            (a * b).sum(1)
        )

    scores = np.concatenate(scores)

    return float(
        roc_auc_score(y, scores)
    )


# ==========================================
# 3. E34-A: Task structure
# ==========================================

def audit_task_structure():

    rows = []
    classes_rows = []
    label_sets = {}

    for sample in SAMPLES:

        labels = LABELS[sample]
        valid = VALID[sample]

        counts = pd.Series(
            labels[valid]
        ).value_counts()

        p = (
            counts / counts.sum()
        ).to_numpy()

        entropy = -np.sum(
            p * np.log(p)
        )

        rows.append({

            "sample": sample,
            "patient_id": PATIENT[sample],
            "N": len(labels),
            "valid_N": int(valid.sum()),
            "K": len(counts),

            "class_entropy": entropy,

            "normalized_entropy":
                entropy / np.log(len(counts)),

            "effective_classes":
                np.exp(entropy),

            "majority_fraction": p.max(),

            "minority_fraction": p.min(),

            "imbalance_ratio":
                counts.max() / counts.min()
        })

        for name, count in counts.items():

            classes_rows.append({

                "sample": sample,

                "region": name,

                "count": count,

                "fraction":
                    count / counts.sum()
            })

        # Normalize spelling only.
        # Do not merge biological categories.

        label_sets[sample] = {

            str(c).strip().casefold()
            .replace("tumour", "tumor")

            for c in counts.index
        }

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "task_structure.csv",
        index=False
    )

    pd.DataFrame(classes_rows).to_csv(
        OUT / "class_composition.csv",
        index=False
    )

    overlap = pd.DataFrame(

        index=SAMPLES,

        columns=SAMPLES,

        dtype=float
    )

    for s in SAMPLES:

        for t in SAMPLES:

            a = label_sets[s]
            b = label_sets[t]

            overlap.loc[s, t] = (
                len(a & b) / len(a | b)
            )

    overlap.to_csv(
        OUT / "label_jaccard.csv"
    )

    print("\n===== E34-A TASK STRUCTURE =====")

    print(
        df.round(4).to_string(index=False)
    )

    print("\n===== LABEL JACCARD =====")

    print(
        overlap.round(3).to_string()
    )


# ==========================================
# 4. E34-B: Modality discrimination
# ==========================================

def audit_modalities():

    rows = []

    for sample in SAMPLES:

        data = DATA[sample]

        with np.load(
            BASE / sample / "rna_assets.npz",
            allow_pickle=False
        ) as f:

            hvg = f["hvg"].astype(np.float32)

        assert hvg.shape[0] == data.n

        normalized = [

            unit_centered(x)

            for x in data.views
        ]

        # Equal energy per histology scale.

        he_all = np.concatenate(
            normalized[1:],
            axis=1
        )

        features = {

            "RNA_HVG": hvg,

            "scGPT": data.views[0],

            "HE55": data.views[1],

            "HE100": data.views[2],

            "HE200": data.views[3],

            "HE400": data.views[4],

            "HE800": data.views[5],

            "HE_All": he_all,

            "RNA_HE_Equal": np.concatenate([

                normalized[0],

                he_all / np.sqrt(5)

            ], axis=1)
        }

        row = {
            "sample": sample
        }

        for name, x in features.items():

            row[name] = pair_auc(
                x, sample
            )

        row["RNA_minus_HE"] = (
            row["scGPT"] - row["HE_All"]
        )

        rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "modality_auc.csv",
        index=False
    )

    print("\n===== E34-B MODALITY PAIR AUC =====")

    print(
        df.round(4).to_string(index=False)
    )


# ==========================================
# 5. E34-C: Graph compatibility
# ==========================================

def audit_graphs():

    rows = []
    region_rows = []

    for sample in SAMPLES:

        data = DATA[sample]

        labels = LABELS[sample]
        valid = VALID[sample]

        counts = pd.Series(
            labels[valid]
        ).value_counts().to_numpy()

        n = counts.sum()

        # Exact null under random permutation
        # of labels, preserving class counts.

        chance = (

            np.sum(counts * (counts - 1))

            / (n * (n - 1))
        )

        for name, types in [

            ("Spatial", [1, 3]),

            ("Expression", [2, 3]),

            ("Both", [3])

        ]:

            keep = (

                np.isin(data.edge_type, types)

                & (data.src != data.dst)

                & valid[data.src]

                & valid[data.dst]
            )

            src = data.src[keep]
            dst = data.dst[keep]

            if not len(src):
                continue

            same = labels[src] == labels[dst]

            homophily = same.mean()

            adjusted = (

                (homophily - chance)

                / max(1 - chance, 1e-8)
            )

            regional = []

            for c in np.unique(labels[valid]):

                select = labels[src] == c

                if not select.any():
                    continue

                rate = same[select].mean()

                regional.append(rate)

                region_rows.append({

                    "sample": sample,

                    "graph": name,

                    "region": c,

                    "edges": select.sum(),

                    "homophily": rate
                })

            rows.append({

                "sample": sample,

                "graph": name,

                "directed_edges": len(src),

                "homophily": homophily,

                "chance": chance,

                "adjusted_homophily": adjusted,

                "macro_homophily":
                    np.mean(regional)
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "graph_compatibility.csv",
        index=False
    )

    pd.DataFrame(region_rows).to_csv(
        OUT / "regional_graph_compatibility.csv",
        index=False
    )

    print("\n===== E34-C ADJUSTED GRAPH HOMOPHILY =====")

    print(

        df.pivot_table(

            index="sample",

            columns="graph",

            values="adjusted_homophily"

        ).round(4).to_string()
    )


# ==========================================
# 6. Checkpoint loading
# ==========================================

def restore(path, name):

    assert path.exists(), path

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
        ), key

    assert ckpt["model"] == name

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

    return model, norm


# ==========================================
# 7. Extract frozen representations
# ==========================================

@torch.inference_mode()
def extract(model, norm, sample):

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

    x = model.fusion(
        views, mask
    )

    stages = [
        model.final_norm(x).cpu().numpy()
    ]

    for t in range(args.loops):

        block = (

            model.blocks[0]

            if model.shared

            else model.blocks[t]
        )

        x = block(x, graph)

        stages.append(

            model.final_norm(x)
            .cpu().numpy()
        )

    return stages


# ==========================================
# 8. Multiple clustering readouts
# ==========================================

def readouts(z, k, seed):

    x32 = PCA(

        n_components=min(
            32, z.shape[1], len(z)-1
        ),

        svd_solver="randomized",

        random_state=seed

    ).fit_transform(z)

    x128 = z - z.mean(0)

    output = {}

    for name, x in [

        ("GMM32", x32),

        ("GMM128", x128)

    ]:

        x = x / max(

            float(np.sqrt(np.mean(x**2))),

            1e-8
        )

        output[name] = GaussianMixture(

            n_components=k,

            covariance_type="tied",

            reg_covar=1e-3,

            n_init=10,

            max_iter=300,

            random_state=seed

        ).fit_predict(x)

    output["KMeans32"] = KMeans(

        n_clusters=k,

        n_init=20,

        random_state=seed

    ).fit_predict(x32)

    return output


# ==========================================
# 9. E34-D: Transfer matrix
# ==========================================

def audit_transfer():

    rows = []

    local_dir = Path(args.local_dir)

    assert all(
        0 <= step <= args.loops
        for step in args.steps
    )

    for seed in args.seeds:

        for name in args.models:

            for source in SAMPLES:

                path = local_dir / (

                    f"{name}_{source}_{seed}.pt"
                )

                model, norm = restore(
                    path, name
                )

                for target in SAMPLES:

                    stages = extract(
                        model,
                        norm,
                        target
                    )

                    valid = VALID[target]
                    labels = LABELS[target]

                    k = len(
                        np.unique(labels[valid])
                    )

                    for step in args.steps:

                        z = stages[step]

                        preds = readouts(
                            z, k, seed
                        )

                        row = {

                            "model": name,

                            "seed": seed,

                            "source": source,

                            "target": target,

                            "step": step,

                            "patient_relation":
                                patient_relation(
                                    source, target
                                ),

                            "PairAUC":
                                pair_auc(z, target)
                        }

                        for method, pred in preds.items():

                            row[method] = (

                                adjusted_rand_score(

                                    labels[valid],

                                    pred[valid]
                                )
                            )

                        rows.append(row)

                        print(

                            name,

                            f"{source}->{target}",

                            f"Stage={step}",

                            f"GMM32={row['GMM32']:.4f}",

                            f"GMM128={row['GMM128']:.4f}",

                            f"AUC={row['PairAUC']:.4f}",

                            flush=True
                        )

                del model

                pd.DataFrame(rows).to_csv(

                    OUT / "transfer_metrics.csv",

                    index=False
                )

    df = pd.DataFrame(rows)

    metrics = [

        "GMM32",

        "GMM128",

        "KMeans32",

        "PairAUC"
    ]

    # Each transferred encoder is compared
    # against the target's own local encoder.

    diagonal = df[
        df.source == df.target
    ].copy()

    keys = [

        "model",

        "seed",

        "target",

        "step"
    ]

    diagonal = diagonal[
        keys + metrics
    ].rename(columns={

        m: f"{m}_local"

        for m in metrics
    })

    df = df.merge(

        diagonal,

        on=keys,

        validate="many_to_one"
    )

    for m in metrics:

        df[f"{m}_delta"] = (

            df[m] - df[f"{m}_local"]
        )

    df.to_csv(

        OUT / "transfer_metrics.csv",

        index=False
    )

    for name in args.models:

        for step in args.steps:

            subset = df[

                (df.model == name)

                & (df.step == step)
            ]

            for metric in metrics:

                matrix = subset.pivot_table(

                    index="source",

                    columns="target",

                    values=metric
                )

                matrix.to_csv(

                    OUT / (

                        f"{name}_stage{step}_{metric}.csv"
                    )
                )

            print(

                "\n===== TRANSFER MATRIX =====",

                name,

                "Stage", step
            )

            print(

                subset.pivot_table(

                    index="source",

                    columns="target",

                    values="GMM32"

                ).round(3).to_string()
            )

    cross = df[
        df.source != df.target
    ]

    print("\n===== E34-D CROSS-SLICE TRANSFER =====")

    print(

        cross.groupby([

            "model",

            "step",

            "patient_relation"

        ])[

            metrics

            + [f"{m}_delta" for m in metrics]

        ].mean().round(4).to_string()
    )


# ==========================================
# 10. E34-E: Gradient conflict
# ==========================================

def audit_gradients():

    rows = []

    joint_dir = Path(args.joint_dir)

    for seed in args.seeds:

        for name in args.models:

            path = joint_dir / (

                f"{name}_joint_{seed}.pt"
            )

            model, norm = restore(
                path, name
            )

            model.train()

            selected = [

                (key, param)

                for key, param in model.named_parameters()

                if key.startswith(
                    ("fusion.", "blocks.")
                )

                and param.requires_grad
            ]

            names = [
                x[0] for x in selected
            ]

            params = [
                x[1] for x in selected
            ]

            for repeat in range(
                args.gradient_repeats
            ):

                vectors = {

                    "fusion": [],

                    "blocks": []
                }

                losses = []

                for sample in SAMPLES:

                    data = DATA[sample]

                    views = normalized_views(
                        data, norm
                    )

                    graph = data.graph(
                        model.use_graph
                    )

                    generator = torch.Generator(
                        device=DEVICE
                    )

                    generator.manual_seed(

                        seed + 34000 + repeat
                    )

                    loss, _ = objective(

                        model,

                        views,

                        graph,

                        generator
                    )

                    grads = torch.autograd.grad(

                        loss,

                        params,

                        allow_unused=True
                    )

                    losses.append(
                        loss.detach().item()
                    )

                    for group in vectors:

                        pieces = []

                        for key, param, grad in zip(
                            names, params, grads
                        ):

                            if not key.startswith(
                                group + "."
                            ):
                                continue

                            if grad is None:

                                grad = torch.zeros_like(
                                    param
                                )

                            pieces.append(

                                grad.detach()
                                .reshape(-1)
                                .cpu()
                                .numpy()
                            )

                        vectors[group].append(

                            np.concatenate(pieces)
                        )

                    print(

                        "GRADIENT",

                        name,

                        sample,

                        "Repeat", repeat,

                        "Loss",

                        round(losses[-1], 5),

                        flush=True
                    )

                    del grads, loss, views, graph

                grams = {}

                for group, vec in vectors.items():

                    x = np.stack(vec)

                    assert np.isfinite(x).all()

                    grams[group] = (

                        x @ x.T
                    ).astype(np.float64)

                # Combined encoder gradient,
                # excluding decoder parameters.

                grams["backbone"] = (

                    grams["fusion"]

                    + grams["blocks"]
                )

                for group, gram in grams.items():

                    norms = np.sqrt(

                        np.maximum(
                            np.diag(gram), 0
                        )
                    )

                    denom = (

                        norms[:, None]

                        * norms[None, :]
                    )

                    cosine = np.divide(

                        gram,

                        denom,

                        out=np.full_like(
                            gram, np.nan
                        ),

                        where=denom > 1e-12
                    )

                    cosine = np.clip(
                        cosine, -1, 1
                    )

                    for i, s in enumerate(SAMPLES):

                        for j, t in enumerate(SAMPLES):

                            rows.append({

                                "model": name,

                                "seed": seed,

                                "repeat": repeat,

                                "group": group,

                                "source": s,

                                "target": t,

                                "cosine": cosine[i, j],

                                "dot_product":
                                    gram[i, j],

                                "source_grad_norm":
                                    norms[i],

                                "target_grad_norm":
                                    norms[j],

                                "source_loss":
                                    losses[i],

                                "target_loss":
                                    losses[j]
                            })

                pd.DataFrame(rows).to_csv(

                    OUT / "gradient_metrics.csv",

                    index=False
                )

            del model

    df = pd.DataFrame(rows)

    df.to_csv(

        OUT / "gradient_metrics.csv",

        index=False
    )

    for name in args.models:

        for group in [
            "fusion", "blocks", "backbone"
        ]:

            subset = df[

                (df.model == name)

                & (df.group == group)
            ]

            matrix = subset.pivot_table(

                index="source",

                columns="target",

                values="cosine"
            )

            matrix.to_csv(

                OUT / f"{name}_{group}_gradient.csv"
            )

            print(

                "\n===== GRADIENT MATRIX =====",

                name,

                group
            )

            print(

                matrix.round(3).to_string()
            )

    cross = df[
        df.source != df.target
    ].dropna(subset=["cosine"]).copy()

    cross["conflict"] = (
        cross.cosine < 0
    )

    print("\n===== E34-E GRADIENT CONFLICT =====")

    print(

        cross.groupby([

            "model", "group"

        ]).agg(

            mean_cosine=("cosine", "mean"),

            conflict_fraction=("conflict", "mean"),

            worst_cosine=("cosine", "min")

        ).round(4).to_string()
    )


# ==========================================
# 11. Main
# ==========================================

with threadpool_limits(
    limits=args.threads
):

    if "data" in args.audit:

        audit_task_structure()

        audit_modalities()

        audit_graphs()

    if "transfer" in args.audit:

        audit_transfer()

    if "gradient" in args.audit:

        audit_gradients()

print("\nFinished:", OUT)

