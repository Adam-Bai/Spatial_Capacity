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

parser.add_argument("--conditions", nargs="+",
    default=["GlobalRelation", "TaskRelation"])
parser.add_argument("--swap-repeats", type=int, default=3)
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
    ROOT / "results/E35_task_loop"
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

        src, dst, edge_type = graph[:3]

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
            + (graph[3][edge_type] if len(graph) == 4 else 0.0)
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
# 1. Task-conditional graph propagation
# ==========================================

from itertools import combinations
from sklearn.metrics import roc_auc_score

BaseModel = TissueModel

BIAS_RECORDS = []

TRAIN_DONORS = []


class TaskLoop(BaseModel):

    def __init__(self, condition):

        super().__init__("GraphLoop")

        assert condition in [
            "GlobalRelation",
            "TaskRelation"
        ]

        self.name = condition

        self.condition = condition

        self.override_context = None

        d = args.dim

        self.context_head = nn.Sequential(

            nn.LayerNorm(2 * d),

            nn.Linear(2 * d, 64),

            nn.GELU(),

            nn.Linear(64, 4 * args.heads)
        )

        # Both models initially behave
        # exactly like the original GraphLoop.

        nn.init.zeros_(
            self.context_head[-1].weight
        )

        nn.init.zeros_(
            self.context_head[-1].bias
        )

    def summarize(self, x):

        # Do not allow gradients through
        # the slice-level statistic itself.

        x = x.detach()

        mean = x.mean(dim=0)

        std = torch.sqrt(

            x.var(
                dim=0,
                unbiased=False
            ) + 1e-6
        )

        return torch.cat([
            mean, std
        ])

    def contextual_bias(self, context):

        bias = self.context_head(
            context
        )

        bias = 2.0 * torch.tanh(bias)

        bias = bias.reshape(
            4, args.heads
        )

        # Remove softmax-invariant
        # common shifts.

        return (
            bias - bias.mean(
                dim=0, keepdim=True
            )
        )

    def encode(
        self,
        views,
        mask,
        graph,
        track=False
    ):

        x = self.fusion(
            views, mask
        )

        context = self.summarize(x)

        if self.condition == "GlobalRelation":

            context = torch.zeros_like(
                context
            )

        elif self.override_context is not None:

            context = self.override_context

        bias = self.contextual_bias(
            context
        )

        conditional_graph = (
            *graph[:3], bias
        )

        changes = []

        for t in range(args.loops):

            old = x

            x = self.blocks[0](

                x,

                conditional_graph
            )

            if track:

                changes.append(

                    (x-old)
                    .square()
                    .mean(dim=1)
                    .sqrt()
                    .detach()
                )

        z = self.final_norm(x)

        if not self.training:

            self.last_bias = (

                bias.detach()
                .cpu().numpy()
            )

            self.last_z = (

                z.detach()
                .cpu().numpy()
            )

        return z, changes


TissueModel = TaskLoop


# ==========================================
# 2. Balanced biological relation audit
# ==========================================

def balanced_auc(z, labels, valid, seed):

    rng = np.random.default_rng(seed)

    groups = [

        np.flatnonzero(
            valid & (labels == c)
        )

        for c in np.unique(labels[valid])
    ]

    z = z - z.mean(0)

    z /= np.maximum(

        np.linalg.norm(
            z, axis=1, keepdims=True
        ),

        1e-8
    )

    scores = []
    targets = []

    positive = [
        g for g in groups
        if len(g) >= 2
    ]

    negative = list(
        combinations(groups, 2)
    )

    count = 12000

    m = int(np.ceil(
        count / len(positive)
    ))

    for g in positive:

        a = rng.integers(
            len(g), size=m
        )

        b = (

            a + rng.integers(
                1, len(g), size=m
            )

        ) % len(g)

        scores.extend(
            (z[g[a]] * z[g[b]]).sum(1)
        )

        targets.extend(
            np.ones(m)
        )

    m = int(np.ceil(
        count / len(negative)
    ))

    for a, b in negative:

        i = rng.choice(
            a, size=m, replace=True
        )

        j = rng.choice(
            b, size=m, replace=True
        )

        scores.extend(
            (z[i] * z[j]).sum(1)
        )

        targets.extend(
            np.zeros(m)
        )

    return roc_auc_score(
        targets, scores
    )


def full_gmm(z, k, seed):

    x = z - z.mean(0)

    x /= max(

        float(
            np.sqrt(np.mean(x**2))
        ),

        1e-8
    )

    return GaussianMixture(

        n_components=k,

        covariance_type="tied",

        reg_covar=1e-3,

        n_init=10,

        max_iter=300,

        random_state=seed

    ).fit_predict(x)


# ==========================================
# 3. Counterfactual task context
# ==========================================

@torch.inference_mode()
def donor_context(model, sample, norm):

    data = DATA[sample]

    views = normalized_views(
        data, norm
    )

    mask = torch.zeros(

        data.n, M,

        dtype=torch.bool,

        device=DEVICE
    )

    model.eval()

    state = model.fusion(
        views, mask
    )

    return model.summarize(state)


base_evaluate = evaluate


def evaluate_once(
    model, sample, norm,
    seed, tag, phase, donor
):

    base_evaluate(

        model,

        sample,

        norm,

        seed,

        tag,

        phase
    )

    z = model.last_z

    with np.load(

        BASE / sample / "rna_assets.npz",

        allow_pickle=False

    ) as f:

        labels = f["labels"].astype(str)
        valid = f["valid"].astype(bool)

    k = len(np.unique(labels[valid]))

    pred = full_gmm(
        z, k, seed
    )

    results = RESULTS[-1]

    assert results["sample"] == sample
    assert results["tag"] == tag

    results.update({

        "donor": donor,

        "GMM128_ARI":
            adjusted_rand_score(
                labels[valid],
                pred[valid]
            ),

        "PairAUC":
            balanced_auc(
                z, labels, valid, seed
            )
    })

    base_bias = (

        model.blocks[0]
        .attn.edge_bias.weight
        .detach().cpu().numpy()
    )

    effective_bias = (
        base_bias + model.last_bias
    )

    for j, relation in enumerate([

        "Self",

        "Spatial",

        "Expression",

        "Both"

    ]):

        BIAS_RECORDS.append({

            "sample": sample,

            "model": model.name,

            "phase": phase,

            "seed": seed,

            "donor": donor,

            "relation": relation,

            "context_bias":
                model.last_bias[j].mean(),

            "total_bias":
                effective_bias[j].mean(),

            "context_bias_std":
                model.last_bias[j].std()
        })

    print(

        "CONTEXT",

        sample,

        model.name,

        "Donor", donor,

        "GMM128",
        round(results["GMM128_ARI"], 5),

        "PairAUC",
        round(results["PairAUC"], 5),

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

    evaluate_once(

        model, sample, norm,

        seed, tag, phase, sample
    )

    if model.condition != "TaskRelation":
        return

    donors = [

        s for s in TRAIN_DONORS

        if s != sample
    ]

    rng = np.random.default_rng(

        seed + 35000 + int(sample[1:])
    )

    count = min(
        len(donors),
        args.swap_repeats
    )

    donors = rng.choice(

        sorted(donors),

        size=count,

        replace=False
    )

    original_name = model.name

    try:

        model.name = "TaskRelationSwap"

        for donor in donors:

            donor = str(donor)

            model.override_context = (
                donor_context(
                    model,
                    donor,
                    norm
                )
            )

            evaluate_once(

                model,

                sample,

                norm,

                seed,

                f"{tag}_swap_{donor}",

                phase,

                donor
            )

    finally:

        model.name = original_name

        model.override_context = None

    pd.DataFrame(
        BIAS_RECORDS
    ).to_csv(

        OUT / "relation_bias.csv",

        index=False
    )


# ==========================================
# 4. Controlled training protocols
# ==========================================

assert set(args.conditions) <= {

    "GlobalRelation",

    "TaskRelation"
}

assert args.mode in [
    "joint", "transfer"
]

if args.mode == "joint":

    train_samples = SAMPLES
    test_samples = SAMPLES

else:

    assert len(args.holdout) > 0

    assert set(args.holdout) <= set(SAMPLES)

    train_samples = [

        s for s in SAMPLES

        if s not in args.holdout
    ]

    test_samples = args.holdout

assert train_samples

TRAIN_DONORS = train_samples

with threadpool_limits(
    limits=args.threads
):

    for seed in args.seeds:

        for condition in args.conditions:

            tag = (

                f"{condition}_{args.mode}_{seed}"
            )

            run(

                condition,

                train_samples,

                test_samples,

                seed,

                tag
            )


# ==========================================
# 5. Evaluation summaries
# ==========================================

df = pd.DataFrame(RESULTS)

df.to_csv(

    OUT / "metrics.csv",

    index=False
)

slice_mean = df.groupby([

    "phase",

    "model",

    "sample"

])[[
    "ARI",

    "GMM128_ARI",

    "NMI",

    "macro_F1",

    "PairAUC"

]].mean().reset_index()

slice_mean.to_csv(

    OUT / "slice_metrics.csv",

    index=False
)

columns = [

    "ARI",

    "GMM128_ARI",

    "NMI",

    "macro_F1",

    "PairAUC"
]

summary = slice_mean.groupby([

    "phase",

    "model"

])[columns].mean()

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E35 SLICE ARI =====")

print(

    slice_mean.pivot(

        index="sample",

        columns=["phase", "model"],

        values="ARI"

    ).round(4).to_string()
)

print("\n===== E35 SLICE PAIR AUC =====")

print(

    slice_mean.pivot(

        index="sample",

        columns=["phase", "model"],

        values="PairAUC"

    ).round(4).to_string()
)

print("\n===== E35 SUMMARY =====")

print(
    summary.round(5).to_string()
)

bias = pd.DataFrame(BIAS_RECORDS)

bias.to_csv(

    OUT / "relation_bias.csv",

    index=False
)

own = bias[
    bias.model == "TaskRelation"
]

if len(own):

    print("\n===== E35 TASK RELATION BIAS =====")

    print(

        own.pivot_table(

            index="sample",

            columns="relation",

            values="context_bias"

        ).round(4).to_string()
    )

print("\nFinished:", OUT)

