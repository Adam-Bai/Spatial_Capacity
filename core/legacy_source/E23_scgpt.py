import json
import argparse
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.sparse import csc_matrix

parser = argparse.ArgumentParser()

parser.add_argument("--sample", default="M2")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--max-length", type=int, default=1200)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

ROOT = Path("data/geo/raw")

MODEL = Path(
    "models/scgpt-spatial/scGPT_spatial_v1"
)

OUT = Path("results/E23_scgpt") / (
    args.sample + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

DEVICE = torch.device("cuda")

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

torch.manual_seed(args.seed)
torch.set_float32_matmul_precision("high")

# ======================================
# 1. Official model configuration
# ======================================

with open(MODEL / "args.json") as f:
    config = json.load(f)

with open(MODEL / "vocab.json") as f:
    vocab = json.load(f)

print("\n===== MODEL CONFIG =====")

print(json.dumps(config, indent=2))

D = int(config["embsize"])
HEADS = int(config["nheads"])
HIDDEN = int(config["d_hid"])
LAYERS = int(config["nlayers"])

PAD_TOKEN = config["pad_token"]
PAD_VALUE = config["pad_value"]

for token in ["<pad>", "<cls>", "<eoc>"]:
    if token not in vocab:
        vocab[token] = max(vocab.values()) + 1

PAD_ID = vocab[PAD_TOKEN]
CLS_ID = vocab["<cls>"]

print("Embedding dimension:", D)
print("Transformer layers:", LAYERS)
print("Attention heads:", HEADS)
print("Vocabulary size:", len(vocab))

# ======================================
# 2. Load original RNA count matrix
# ======================================

if args.sample == "BRCA1":
    path = Path("data/external/BRCA1/filtered_feature_bc_matrix.h5")
else:
    path = next(ROOT.glob(
        f"*_{args.sample}_filtered_feature_bc_matrix.h5"
    ))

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

    genes = np.array([
        g.decode()
        for g in m["features/name"][:]
    ])

    barcodes = np.array([
        b.decode()
        for b in m["barcodes"][:]
    ])

    if "feature_type" in m["features"]:

        types = np.array([
            g.decode()
            for g in m["features/feature_type"][:]
        ])

        keep = types == "Gene Expression"

        X = X[keep, :]
        genes = genes[keep]

X = X.T.tocsr().astype(np.float32)

X.sum_duplicates()
X.eliminate_zeros()

umi = np.asarray(X.sum(axis=1)).ravel()

print("\nOriginal RNA:", X.shape)

# ======================================
# 3. Official vocabulary matching
# ======================================

matched = np.array([
    g in vocab for g in genes
])

print(
    "Matched genes:",
    matched.sum(),
    "/",
    len(genes)
)

X = X[:, matched].tocsr()

gene_ids = np.array([
    vocab[g] for g in genes[matched]
], dtype=np.int64)

assert X.nnz > 0

matched_umi = np.asarray(
    X.sum(axis=1)
).ravel()

print(
    "UMI coverage:",
    matched_umi.sum() /
    max(umi.sum(), 1)
)

# ======================================
# 4. Official gene normalization
# ======================================

stats = pd.read_csv(
    MODEL / "all_dict_mean_std.csv",
    index_col=0
)

stats.index = pd.to_numeric(
    stats.index, errors="raise"
).astype(int)

assert "mean" in stats.columns
assert stats.index.is_unique

# Official inference normalizes by
# the slide-wide mean of nonzero counts.

slide_mean = X.data.mean()

assert np.isfinite(slide_mean)
assert slide_mean > 0

X.data /= slide_mean

means = stats["mean"].reindex(
    gene_ids
).to_numpy(dtype=np.float64)

# Fallback for missing gene statistics:
# nonzero mean on the current slide.

missing = (
    ~np.isfinite(means)
    | (means <= 0)
)

if missing.any():

    C = X.tocsc()

    for j in np.flatnonzero(missing):

        values = C.data[
            C.indptr[j]:C.indptr[j+1]
        ]

        means[j] = (
            values.mean()
            if len(values) else 1.0
        )

print("Slide nonzero mean:", slide_mean)
print("Fallback gene statistics:", missing.sum())

assert np.isfinite(means).all()
assert (means > 0).all()

X.data /= means[X.indices].astype(
    np.float32
)

# ======================================
# 5. Native PyTorch encoder
# ======================================

class GeneEncoder(nn.Module):

    def __init__(self, n_tokens):

        super().__init__()

        self.embedding = nn.Embedding(
            n_tokens,
            D,
            padding_idx=PAD_ID
        )

        self.enc_norm = nn.LayerNorm(D)

    def forward(self, x):

        return self.enc_norm(
            self.embedding(x)
        )


class ValueEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.linear1 = nn.Linear(1, D)
        self.linear2 = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)

    def forward(self, x):

        x = x.unsqueeze(-1).clamp(max=512)

        x = F.relu(self.linear1(x))
        x = self.linear2(x)

        return self.norm(x)


class SpatialEncoder(nn.Module):

    def __init__(self, n_tokens):

        super().__init__()

        self.encoder = GeneEncoder(n_tokens)

        self.value_encoder = ValueEncoder()

        layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=HEADS,
            dim_feedforward=HIDDEN,
            dropout=float(config["dropout"]),
            activation="relu",
            batch_first=True,
            norm_first=False
        )

        self.transformer_encoder = (
            nn.TransformerEncoder(
                layer,
                num_layers=LAYERS,
                enable_nested_tensor=False
            )
        )

    def forward(self, genes, values):

        padding_mask = genes.eq(PAD_ID)

        x = (
            self.encoder(genes)
            + self.value_encoder(values)
        )

        x = self.transformer_encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        return F.normalize(
            x[:, 0, :],
            dim=1
        )


# ======================================
# 6. Strict pretrained weight loading
# ======================================

checkpoint = torch.load(
    MODEL / "best_model.pt",
    map_location="cpu",
    weights_only=True
)

if "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

checkpoint = {
    k.removeprefix("module."): v
    for k, v in checkpoint.items()
}

n_tokens = checkpoint[
    "encoder.embedding.weight"
].shape[0]

assert max(vocab.values()) < n_tokens

model = SpatialEncoder(n_tokens)

required = model.state_dict()

selected = {}

for key, value in checkpoint.items():

    # FlashAttention -> native PyTorch
    key = key.replace(
        "Wqkv.", "in_proj_"
    )

    if key in required:

        assert (
            value.shape == required[key].shape
        ), (
            key,
            value.shape,
            required[key].shape
        )

        selected[key] = value

missing_weights = (
    set(required) - set(selected)
)

assert not missing_weights, (
    "Missing encoder weights:",
    sorted(missing_weights)
)

model.load_state_dict(
    selected,
    strict=True
)

model = model.to(DEVICE)
model.eval()
model.requires_grad_(False)

print("\n===== WEIGHT LOADING =====")

print(
    "Loaded encoder tensors:",
    len(selected),
    "/",
    len(required)
)

print("Missing encoder weights: 0")

print(
    "Encoder parameters:",
    sum(p.numel() for p in model.parameters())
)

# ======================================
# 7. Official-style 51-bin tokenization
# ======================================



def legacy_tokenize(i):

    rng = np.random.default_rng(
        args.seed + i
    )

    start = X.indptr[i]
    end = X.indptr[i+1]

    columns = X.indices[start:end]
    values = X.data[start:end].copy()

    ids = gene_ids[columns]

    if len(values):

        edges = np.quantile(
            values,
            np.linspace(0, 1, 50)
        )

        left = np.digitize(
            values, edges
        )

        right = np.digitize(
            values, edges, right=True
        )

        binned = np.ceil(
            left
            + rng.random(len(values))
            * (right - left)
        ).astype(np.float32)

        binned = np.clip(
            binned, 1, 50
        )

    else:

        binned = np.empty(
            0, dtype=np.float32
        )

    # Official-style random gene sampling
    # when sequence exceeds max_length.

    cap = args.max_length - 1

    if len(ids) > cap:

        take = rng.choice(
            len(ids),
            size=cap,
            replace=False
        )

        ids = ids[take]
        binned = binned[take]

    ids = np.insert(ids, 0, CLS_ID)

    binned = np.insert(
        binned, 0, PAD_VALUE
    )

    return ids, binned


# ========================================
# E23: scGPT input capacity audit
# ========================================

import time

N = len(barcodes)
MAX_LENGTH = args.max_length

indices = np.arange(N)

if args.limit > 0:
    indices = indices[:args.limit]

CONFIGS = [
    ("Legacy1200", 1200, "legacy", 42),
    ("Random512", 512, "random", 42),
    ("Random1200", 1200, "random", 42),
    ("Random2400", 2400, "random", 42),
    ("Random4096", 4096, "random", 42),
    ("Repeat1200", 1200, "random", 123),
    ("Top1200", 1200, "top", 42)
]

CONFIGS = [
    c for c in CONFIGS
    if c[1] <= MAX_LENGTH
]

print("\n===== E23 TOKEN AUDIT =====")

detected = np.diff(X.indptr)

print(
    pd.Series(detected).describe(
        percentiles=[.25,.5,.75,.9,.95,.99]
    )
)

print(
    "Duplicate vocabulary IDs:",
    len(gene_ids) - len(np.unique(gene_ids))
)

print(
    "Empty matched spots:",
    (detected == 0).sum()
)

audit = []
outputs = {}

# ========================================
# 1. Controlled tokenization
# ========================================

def controlled_tokenize(i, length, mode, sample_seed):

    start = X.indptr[i]
    end = X.indptr[i+1]

    columns = X.indices[start:end]

    values = X.data[start:end].copy()

    ids = gene_ids[columns]

    # Same binning seed for every configuration.
    # Changing sampling seed must not change bins.

    bin_rng = np.random.default_rng(
        args.seed + i
    )

    if len(values):

        edges = np.quantile(
            values,
            np.linspace(0,1,50)
        )

        left = np.digitize(
            values, edges
        )

        right = np.digitize(
            values, edges, right=True
        )

        bins = np.ceil(
            left +
            bin_rng.random(len(values)) *
            (right-left)
        )

        bins = np.clip(
            bins, 1, 50
        ).astype(np.float32)

    else:

        bins = np.empty(
            0, dtype=np.float32
        )

    cap = length-1

    if len(ids) > cap:

        if mode == "random":

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [sample_seed, int(i), 2023]
                )
            )

            # One permutation per spot.
            # Short sequences are subsets
            # of the corresponding long sequences.

            take = rng.permutation(
                len(ids)
            )[:cap]

        elif mode == "top":

            # Rank normalized expression.
            # Not a biological importance score.

            take = np.lexsort(
                (ids, -values)
            )[:cap]

        else:

            raise ValueError(mode)

        ids = ids[take]
        bins = bins[take]

    return (
        np.insert(ids,0,CLS_ID),
        np.insert(bins,0,PAD_VALUE)
    )


# ========================================
# 2. Build padded batches
# ========================================

def make_audit_batch(
    indices, length, mode, sample_seed
):

    items = []

    for i in indices:

        if mode == "legacy":

            previous = args.max_length

            args.max_length = length

            try:
                item = legacy_tokenize(i)
            finally:
                args.max_length = previous

        else:

            item = controlled_tokenize(
                i,length,mode,sample_seed
            )

        items.append(item)

    L = max(
        len(g) for g,v in items
    )

    genes = np.full(
        (len(items),L),
        PAD_ID,
        dtype=np.int64
    )

    values = np.full(
        (len(items),L),
        PAD_VALUE,
        dtype=np.float32
    )

    retained = []

    for j,(g,v) in enumerate(items):

        genes[j,:len(g)] = g

        values[j,:len(v)] = v

        retained.append(len(g)-1)

    return (
        torch.from_numpy(genes).to(DEVICE),
        torch.from_numpy(values).to(DEVICE),
        np.asarray(retained)
    )


# ========================================
# 3. CLS and masked mean pooling
# ========================================

def encode_both(genes, values):

    padding = genes.eq(PAD_ID)

    h = (
        model.encoder(genes)
        + model.value_encoder(values)
    )

    h = model.transformer_encoder(
        h,
        src_key_padding_mask=padding
    )

    cls = F.normalize(
        h[:,0,:].float(),
        dim=1
    )

    keep = ~padding

    # Exclude CLS and PAD from gene pooling.

    keep[:,0] = False

    pooled = (
        h.float() *
        keep.unsqueeze(-1)
    ).sum(dim=1)

    denominator = (
        keep.sum(dim=1,keepdim=True)
    )

    pooled = pooled / (
        denominator.clamp(min=1)
    )

    pooled = torch.where(
        denominator > 0,
        pooled,
        h[:,0,:].float()
    )

    mean = F.normalize(
        pooled, dim=1
    )

    return cls, mean


# ========================================
# 4. Save representations
# ========================================

def save_embedding(name, pooling, z):

    assert z.shape == (
        len(indices), D
    )

    assert np.isfinite(z).all()

    np.savez_compressed(
        OUT / f"{name}_{pooling}.npz",
        barcode=barcodes[indices],
        embedding=z
    )

    outputs[(name,pooling)] = z

    print(
        name,pooling,
        "shape:",z.shape,
        "variance:",z.var(axis=0).mean(),
        "norm:",
        np.linalg.norm(z,axis=1).mean(),
        flush=True
    )


# ========================================
# 5. Frozen GPU inference
# ========================================

for name,length,mode,sample_seed in CONFIGS:

    # Reduce batch size for longer attention
    # sequences to protect GPU memory.

    batch_size = min(
        args.batch_size,
        max(
            1,
            int(
                args.batch_size *
                (1200/length)**2
            )
        )
    )

    print(
        "\n===== CONFIG",name,"=====",
        flush=True
    )

    print("Tokens:",length)
    print("Batch size:",batch_size)

    cls_parts = []
    mean_parts = []
    retained_parts = []

    torch.cuda.reset_peak_memory_stats()

    start_time = time.time()

    with torch.inference_mode():

        for start in range(
            0,len(indices),batch_size
        ):

            batch = indices[
                start:start+batch_size
            ]

            genes,values,retained = (
                make_audit_batch(
                    batch,
                    length,
                    mode,
                    sample_seed
                )
            )

            cls,mean = encode_both(
                genes,values
            )

            if start == 0:

                # Verify that the original model
                # and the new CLS path agree.

                reference = model(
                    genes,values
                ).float()

                diff = (
                    reference-cls
                ).abs().max().item()

                print(
                    "CLS path max error:",
                    diff
                )

                assert diff < 1e-4

            assert torch.isfinite(cls).all()
            assert torch.isfinite(mean).all()

            cls_parts.append(
                cls.cpu().numpy()
            )

            mean_parts.append(
                mean.cpu().numpy()
            )

            retained_parts.append(retained)

            done = start+len(batch)

            if (
                start == 0
                or done == len(indices)
                or start % 128 == 0
            ):

                print(
                    f"{name}: "
                    f"{done}/{len(indices)} "
                    f"VRAM="
                    f"{torch.cuda.max_memory_allocated()/1024**3:.2f}GB",
                    flush=True
                )

    cls = np.concatenate(
        cls_parts,axis=0
    )

    mean = np.concatenate(
        mean_parts,axis=0
    )

    retained = np.concatenate(
        retained_parts
    )

    save_embedding(name,"CLS",cls)

    if mode != "legacy":

        save_embedding(
            name,"Mean",mean
        )

    nd = detected[indices]

    audit.append({
        "config":name,
        "max_length":length,
        "spots":len(indices),
        "mean_detected":nd.mean(),
        "mean_retained":retained.mean(),
        "median_retained":np.median(retained),
        "truncated_fraction":(
            retained < nd
        ).mean(),
        "token_retention":(
            retained.sum() /
            max(nd.sum(),1)
        ),
        "peak_VRAM_GB":(
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "elapsed_seconds":(
            time.time()-start_time
        )
    })

    pd.DataFrame(audit).to_csv(
        OUT / "token_audit.csv",
        index=False
    )


# ========================================
# 6. Sampling ensemble
# ========================================

for pooling in ["CLS","Mean"]:

    a = ("Random1200",pooling)
    b = ("Repeat1200",pooling)

    if a not in outputs or b not in outputs:
        continue

    z = (
        outputs[a] + outputs[b]
    )/2

    z /= np.maximum(
        np.linalg.norm(
            z,axis=1,keepdims=True
        ),
        1e-12
    )

    save_embedding(
        "Ensemble1200",
        pooling,z
    )


# ========================================
# 7. Representation sensitivity audit
# ========================================

sensitivity = []

for pooling in ["CLS","Mean"]:

    key = ("Random1200",pooling)

    if key not in outputs:
        continue

    baseline = outputs[key]

    for (name,pool),z in outputs.items():

        if pool != pooling:
            continue

        cosine = (
            baseline*z
        ).sum(axis=1)

        # Centering helps detect variation
        # hidden by a common embedding mean.

        a = baseline-baseline.mean(axis=0)
        b = z-z.mean(axis=0)

        centered = (
            (a*b).sum(axis=1) /
            np.maximum(
                np.linalg.norm(a,axis=1) *
                np.linalg.norm(b,axis=1),
                1e-12
            )
        )

        sensitivity.append({
            "config":name,
            "pooling":pool,
            "mean_cosine":cosine.mean(),
            "p05_cosine":np.quantile(cosine,.05),
            "centered_cosine":centered.mean(),
            "feature_variance":z.var(axis=0).mean()
        })

pd.DataFrame(sensitivity).to_csv(
    OUT / "embedding_sensitivity.csv",
    index=False
)

with open(
    OUT / "audit_complete.json","w"
) as f:

    json.dump({
        "sample":args.sample,
        "spots":len(indices),
        "full_spots":N,
        "seed":args.seed,
        "max_length":MAX_LENGTH
    },f,indent=2)

print("\n===== TOKEN AUDIT =====")

print(
    pd.DataFrame(audit)
    .round(4).to_string(index=False)
)

print("\n===== EMBEDDING SENSITIVITY =====")

print(
    pd.DataFrame(sensitivity)
    .round(4).to_string(index=False)
)

print("\nFinished:",OUT)

