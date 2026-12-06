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

parser.add_argument("--data", required=True, help="10x H5 count file")
parser.add_argument("--model", required=True, help="Historical scGPT-spatial model directory")
parser.add_argument("--output", required=True, help="New output directory")
parser.add_argument("--ortholog-report", default=None, help="MGI HOM_ProteinCoding.rpt for mouse inputs")
parser.add_argument("--min-umi-coverage", type=float, default=.5)
args = parser.parse_args()

MODEL = Path(args.model)
OUT = Path(args.output)
OUT.mkdir(parents=True, exist_ok=True)
for f in ["args.json", "vocab.json", "best_model.pt", "all_dict_mean_std.csv"]:
    assert (MODEL/f).is_file(), MODEL/f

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

path = Path(args.data)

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

# Preserve exact human symbol matching for human inputs.
# For mouse, accept only official one-to-one protein-coding orthologs.
original_genes = genes.copy()
if args.ortholog_report:
    orth = pd.read_csv(args.ortholog_report, sep="\t", header=None,
                       usecols=[1,4], dtype=str,
                       names=["mouse","human"]).dropna().drop_duplicates()
    orth = orth[~orth.mouse.duplicated(False) & ~orth.human.duplicated(False)]
    mapping = dict(zip(orth.mouse,orth.human))
    mapped = np.array([mapping.get(g,"") for g in genes])
else:
    mapped = genes.copy()

matched = np.array([g in vocab and g not in ("<pad>","<cls>","<eoc>") for g in mapped])
gene_ids = np.array([vocab[g] for g in mapped[matched]],dtype=np.int64)
assert len(gene_ids)>0, "No vocabulary matches"
pd.DataFrame({"input_gene":original_genes,
              "mapped_gene":mapped,
              "in_vocabulary":matched}).to_csv(OUT/"gene_mapping.csv",index=False)

X = X[:,matched].tocsr()
# Merge duplicate input symbols mapping to the same token, if necessary.
if len(np.unique(gene_ids))!=len(gene_ids):
    from scipy.sparse import csr_matrix
    first = list(dict.fromkeys(gene_ids.tolist()))
    lookup = {g:j for j,g in enumerate(first)}
    to = np.array([lookup[g] for g in gene_ids])
    aggregation = csr_matrix((np.ones(len(to),dtype=np.float32),
                               (np.arange(len(to)),to)),
                              shape=(len(to),len(first)))
    X = (X@aggregation).tocsr()
    gene_ids = np.array(first,dtype=np.int64)
    X.sum_duplicates()
    X.eliminate_zeros()
matched_umi = np.asarray(X.sum(axis=1)).ravel()
coverage = float(matched_umi.sum()/max(umi.sum(),1))
print("Matched genes:",int(matched.sum()),"/",len(genes))
print("Matched unique vocabulary tokens:",len(gene_ids))
print("UMI coverage:",coverage)
print("Spots with no matched molecules:",int((matched_umi==0).sum()))
assert coverage>=args.min_umi_coverage, ("Low vocabulary UMI coverage",coverage)
assert X.nnz>0
(OUT/"mapping_audit.json").write_text(json.dumps({
    "ortholog_report":args.ortholog_report,
    "matched_input_genes":int(matched.sum()),
    "unique_tokens":len(gene_ids),
    "umi_coverage":coverage,
    "empty_matched_spots":int((matched_umi==0).sum())
},indent=2))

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

def tokenize(i):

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


def make_batch(indices):

    batch = [
        tokenize(i)
        for i in indices
    ]

    length = max(
        len(ids) for ids, _ in batch
    )

    genes = np.full(
        (len(batch), length),
        PAD_ID,
        dtype=np.int64
    )

    values = np.full(
        (len(batch), length),
        PAD_VALUE,
        dtype=np.float32
    )

    for j, (ids, expr) in enumerate(batch):

        genes[j, :len(ids)] = ids
        values[j, :len(expr)] = expr

    return (
        torch.from_numpy(genes).to(DEVICE),
        torch.from_numpy(values).to(DEVICE)
    )


# ======================================
# 8. Frozen GPU inference
# ======================================

N = len(barcodes)

indices = np.arange(N)

if args.limit > 0:

    indices = indices[:args.limit]

features = []

print("\n===== RNA EMBEDDING =====")

with torch.inference_mode():

    for start in range(
        0, len(indices), args.batch_size
    ):

        idx = indices[
            start:start + args.batch_size
        ]

        genes_batch, values_batch = (
            make_batch(idx)
        )

        embedding = model(
            genes_batch,
            values_batch
        )

        assert torch.isfinite(
            embedding
        ).all()

        features.append(
            embedding.cpu().numpy()
        )

        done = start + len(idx)

        print(
            f"{done}/{len(indices)} "
            f"({100*done/len(indices):.1f}%) "
            f"tokens={genes_batch.shape[1]} "
            f"VRAM="
            f"{torch.cuda.max_memory_allocated()/1024**3:.2f}GB",
            flush=True
        )

Z = np.concatenate(
    features, axis=0
)

assert Z.shape == (
    len(indices), D
)

assert np.isfinite(Z).all()

# ======================================
# 9. Save results and audit
# ======================================

np.savez_compressed(
    OUT / "rna_embeddings.npz",
    embedding=Z,
    barcode=barcodes[indices],
    umi=umi[indices],
    matched_umi=matched_umi[indices],
    seed=args.seed,
    max_length=args.max_length
)

detected = np.diff(X.indptr)

pd.DataFrame({
    "barcode": barcodes,
    "umi": umi,
    "matched_umi": matched_umi,
    "matched_detected_genes": detected,
    "retained_genes": np.minimum(
        detected, args.max_length - 1
    )
}).to_csv(
    OUT / "tokenization_audit.csv",
    index=False
)

print("\n===== FINISHED =====")

print("Embedding shape:", Z.shape)

print("Finite:", np.isfinite(Z).all())

print(
    "Embedding norm:",
    np.linalg.norm(Z, axis=1).mean()
)

print(
    "Mean feature variance:",
    Z.var(axis=0).mean()
)

print("Output:", OUT)

