from pathlib import Path

# ==========================================
# 1. Recover verified historical interfaces
# ==========================================

src82 = Path("scripts/E78_molecular_relation.py")

source82 = src82.read_text()

marker82 = "\nwith threadpool_limits(limits=4):\n"

assert source82.count(marker82) == 1

prefix82 = source82.split(marker82)[0]

prefix82 = prefix82.replace(
    "results/E78_molecular_relation",
    "results/E82_rna_encoder"
).replace(
    "results/E78_molecular_support",
    "results/E82_molecular_support"
).replace(
    "results/E78_spatial_support",
    "results/E82_spatial_support"
)

exec(
    compile(prefix82,str(src82),"exec"),
    globals()
)

import time
from scipy import sparse
from sklearn.decomposition import PCA, NMF
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score

HVG_NEW = 3000
BASE_DIM = 64
PROGRAM_DIM = 32

RAW_BLOCK = 96
BAND_BLOCK = 32

OUTPUT_DIM = 32
WIDE_DIM = 128

K_NEW = 20
GRAPH_K = 16

THETA = 100.
NOISE_WEIGHT = .5
WHITE_RIDGE = .05

ROWS82 = []
GRAPH82 = []
DIRECTION82 = []


# ==========================================
# 2. Internal split of training molecules
# ==========================================

def split_training_view(A,seed):

    A = A.tocsr().copy()
    A.sum_duplicates()

    assert np.all(A.data>=0)
    assert np.all(A.data==np.floor(A.data))

    rng = np.random.default_rng(seed+82000)

    counts = A.data.astype(np.int64)

    c0 = rng.binomial(counts,.5)

    remaining = counts-c0

    c1 = rng.binomial(remaining,.5)

    c2 = remaining-c1

    def make(data):

        V = sparse.csr_matrix(
            (
                data.astype(np.float32),
                A.indices.copy(),
                A.indptr.copy()
            ),
            shape=A.shape
        )

        V.eliminate_zeros()

        return V

    A0,A1,A2 = map(make,[c0,c1,c2])

    error = A0+A1+A2-A

    error.eliminate_zeros()

    assert error.nnz==0

    print(
        "A molecule split:",
        [int(v.sum()) for v in [A0,A1,A2]],
        flush=True
    )

    return A0,A1,A2


# ==========================================
# 3. Log expression and NB residuals
# ==========================================

def library_size(V):

    return np.asarray(
        V.sum(axis=1)
    ).ravel().astype(np.float64)


def log_matrix(V,genes=None):

    lib = library_size(V)

    L = V.astype(np.float32).multiply(
        (1e4/np.maximum(lib,1))[:,None]
    ).tocsr()

    L.data = np.log1p(L.data)

    if genes is not None:
        return L[:,genes].toarray()

    return L


def select_log_genes(A0):

    L = log_matrix(A0)

    mean = np.asarray(L.mean(0)).ravel()

    var = (
        np.asarray(
            L.multiply(L).mean(0)
        ).ravel()-mean**2
    )

    eligible = np.flatnonzero(var>1e-10)

    assert len(eligible)>=HVG_NEW

    order = np.argsort(
        -var[eligible],kind="stable"
    )

    return eligible[order[:HVG_NEW]]


def nb_matrix(V,genes,gene_prob):

    lib = library_size(V)

    obs = V[:,genes].toarray()

    mu = (
        lib[:,None]
        * gene_prob[genes][None,:]
    )

    R = (
        obs-mu
    ) / np.sqrt(
        mu+mu**2/THETA+1e-8
    )

    R = np.clip(
        R,-np.sqrt(len(lib)),np.sqrt(len(lib))
    )

    assert np.isfinite(R).all()

    return R.astype(np.float32)


def select_nb_genes(A0):

    total = np.asarray(
        A0.sum(0)
    ).ravel().astype(float)

    prob = total/max(total.sum(),1.)

    detected = np.asarray(
        (A0>0).sum(0)
    ).ravel()

    eligible = np.flatnonzero(
        detected>=max(3,int(.01*A0.shape[0]))
    )

    assert len(eligible)>=HVG_NEW

    var = np.zeros(len(eligible))

    for start in range(0,len(eligible),256):

        ids = eligible[start:start+256]

        R = nb_matrix(A0,ids,prob)

        var[start:start+len(ids)] = R.var(0)

    order = np.argsort(
        -var,kind="stable"
    )

    return eligible[order[:HVG_NEW]],prob


# ==========================================
# 4. Shared molecular feature basis
# ==========================================

def fit_pca_views(views,d,seed):

    d = min(
        d,
        views[0].shape[1],
        len(views[0])-1
    )

    model = PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    )

    model.fit(views[0])

    return [
        model.transform(v)
        for v in views
    ]


def scale_views(views):

    mean = views[0].mean(
        0,keepdims=True
    )

    centered = [
        v-mean for v in views
    ]

    rms = np.sqrt(
        np.mean(centered[0]**2)
    )

    assert np.isfinite(rms)
    assert rms>1e-10

    return [
        (v/rms).astype(np.float32)
        for v in centered
    ]


def make_molecular_views(A0,A1,A2,A,seed):

    views = [A0,A1,A2,A]

    log_ids = select_log_genes(A0)

    nb_ids,prob = select_nb_genes(A0)

    logs = [
        log_matrix(V,log_ids)
        for V in views
    ]

    log_basis = scale_views(
        fit_pca_views(
            logs,BASE_DIM,seed
        )
    )

    # Learn gene programs using A0 only.
    nmf = NMF(
        n_components=PROGRAM_DIM,
        init="nndsvda",
        solver="cd",
        max_iter=150,
        random_state=seed
    )

    nmf.fit(logs[0])

    # Remove arbitrary NMF component scaling.

    component_norm = np.linalg.norm(
        nmf.components_,axis=1
    )

    programs = [
        nmf.transform(v)*component_norm
        for v in logs
    ]

    program_basis = scale_views(programs)

    print(
        "NMF iterations:",nmf.n_iter_,
        "relative reconstruction:",
        float(
            nmf.reconstruction_err_
            / max(np.linalg.norm(logs[0]),1e-12)
        ),
        flush=True
    )

    del logs

    nb = [
        nb_matrix(V,nb_ids,prob)
        for V in views
    ]

    nb_basis = scale_views(
        fit_pca_views(
            nb,BASE_DIM,seed
        )
    )

    del nb

    log_nb = [
        np.column_stack([l,r])
        for l,r in zip(
            log_basis,nb_basis
        )
    ]

    base = [
        np.column_stack([l,r,g])
        for l,r,g in zip(
            log_basis,nb_basis,program_basis
        )
    ]

    assert base[0].shape[1]==160

    return {
        "log_nb":log_nb,
        "base":base,
        "program_raw":programs,
        "log_genes":log_ids,
        "nb_genes":nb_ids,
        "nmf_components":nmf.components_,
        "nmf_iterations":nmf.n_iter_
    }


# ==========================================
# 5. Three independent graph operators
# ==========================================

def lazy_operator(W):

    W = W.tocsr().astype(np.float64)

    degree = np.asarray(
        W.sum(1)
    ).ravel()

    inv = np.zeros_like(degree)

    valid = degree>0

    inv[valid] = 1./degree[valid]

    P = sparse.diags(inv) @ W

    # Isolated spots retain their own state.

    P = P+sparse.diags(
        (~valid).astype(float)
    )

    P = .5*sparse.eye(
        W.shape[0],format="csr"
    )+.5*P

    assert np.allclose(
        np.asarray(P.sum(1)).ravel(),
        1.,atol=1e-8
    )

    return P.tocsr()


def molecular_graph(z,k=16):

    model = NearestNeighbors(
        n_neighbors=k+1,
        metric="cosine",
        algorithm="brute",
        n_jobs=1
    )

    model.fit(z)

    distance,index = model.kneighbors(z)

    rr,cc,dd = [],[],[]

    for i in range(len(z)):

        keep = index[i]!=i

        js = index[i][keep][:k]

        ds = distance[i][keep][:k]

        assert len(js)==k

        rr.extend([i]*k)
        cc.extend(js.tolist())
        dd.extend(ds.tolist())

    rr = np.asarray(rr)
    cc = np.asarray(cc)

    dd = np.maximum(
        np.asarray(dd),0
    )

    positive = dd[dd>1e-10]

    tau = (
        np.median(positive)
        if len(positive)
        else 1.
    )

    weights = np.exp(
        -dd/max(tau,1e-8)
    )

    W = sparse.csr_matrix(
        (weights,(rr,cc)),
        shape=(len(z),len(z))
    )

    W = W.maximum(W.T).tocsr()

    W.setdiag(0)
    W.eliminate_zeros()

    return W


def edge_set(W):

    W = W.tocoo()

    return set(
        zip(
            W.row[W.row<W.col],
            W.col[W.row<W.col]
        )
    )


def graph_audit(seed,graphs):

    sets = {}

    for name,W in graphs.items():

        sets[name] = edge_set(W)

        row = {
            "seed":seed,
            "graph":name,
            "Edges":len(sets[name]),
            "MeanDegree":W.nnz/W.shape[0]
        }

        GRAPH82.append(row)

        print("Graph:",row,flush=True)

    names = list(sets)

    for i in range(len(names)):

        for j in range(i+1,len(names)):

            a,b = names[i],names[j]

            union = sets[a]|sets[b]

            score = len(
                sets[a]&sets[b]
            )/max(len(union),1)

            print(
                "Graph overlap",
                a,b,round(score,6)
            )


# ==========================================
# 6. Graph frequency dictionary
# ==========================================

def project_block(views,d,seed):

    return scale_views(
        fit_pca_views(views,d,seed)
    )


def graph_blocks(P,views,seed,mode):

    blocks = [[],[],[]]

    for Z in views:

        Z1 = P@Z
        Z2 = P@Z1
        Z4 = P@(P@Z2)

        if mode=="Bands":

            high = Z-Z1
            mid = Z1-Z4
            low = Z4

            assert np.allclose(
                high+mid+low,
                Z,
                atol=1e-6
            )

            features = [
                low,mid,high
            ]

        elif mode=="Smooth":

            features = [
                Z1,Z2,Z4
            ]

        else:

            raise ValueError(mode)

        for j,v in enumerate(features):

            blocks[j].append(
                v.astype(np.float32)
            )

    return [
        project_block(
            block,BAND_BLOCK,seed
        )
        for block in blocks
    ]


def fuse_blocks(blocks):

    return [
        np.column_stack(
            [b[i] for b in blocks]
        )
        for i in range(4)
    ]


def make_dictionary(base,operators,seed,mode):

    blocks = [
        project_block(
            base,RAW_BLOCK,seed
        )
    ]

    for P in operators:

        blocks.extend(
            graph_blocks(
                P,base,seed,mode
            )
        )

    return fuse_blocks(blocks)


# ==========================================
# 7. Common clustering backend
# ==========================================

def common_gmm(z,seed):

    z = np.asarray(
        z,dtype=np.float64
    )

    z = z-z.mean(0,keepdims=True)

    rms = np.sqrt(np.mean(z**2))

    assert rms>1e-10

    z = z/rms

    model = GaussianMixture(
        n_components=K_NEW,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    )

    q = model.fit(z).predict_proba(z)

    return q,model.converged_


# ==========================================
# 8. Whitening and relation-direction
#    extraction in the wide feature space
# ==========================================

def sym(M):

    return (M+M.T)/2


def normalize_matrix(M):

    return M/max(
        np.linalg.norm(M,"fro"),1e-12
    )


def leading_vectors(M,d):

    eigenvalues,U = np.linalg.eigh(
        sym(M)
    )

    order = np.argsort(
        -eigenvalues,kind="stable"
    )

    return U[:,order[:d]]


def relation_matrices(F,q):

    n,d = F.shape

    nk = np.maximum(
        q.sum(0),1e-12
    )

    mu = q.T@F/nk[:,None]

    norms = np.sqrt(
        np.sum(q*q,axis=0)
    )

    overlap = (
        q.T@q
        / np.maximum(
            norms[:,None]*norms[None,:],
            1e-12
        )
    )

    np.fill_diagonal(overlap,0.)

    C = np.zeros((d,d))

    for k in range(q.shape[1]):

        weight = overlap[k].copy()

        weight /= max(
            weight.sum(),1e-12
        )

        diff = mu[k]-mu

        C += diff.T@(
            weight[:,None]*diff
        )

    # Equal component-level contribution.
    return sym(C/q.shape[1])


def direction_views(dictionary,q_teacher,seed):

    mean = dictionary[0].mean(
        0,keepdims=True
    )

    F = [
        np.asarray(v-mean,dtype=float)
        for v in dictionary
    ]

    F0,F1,F2,FA = F

    n,d = F0.shape

    nk = np.maximum(
        q_teacher.sum(0),1e-12
    )

    mu = (
        q_teacher.T@F0
    )/nk[:,None]

    Cwithin = sym(
        (
            F0.T@F0
            -(mu.T*nk)@mu
        )/n
    )

    ridge = WHITE_RIDGE*max(
        np.trace(Cwithin)/d,
        1e-8
    )

    eigen,U = np.linalg.eigh(
        Cwithin
    )

    eigen = np.maximum(eigen,0)

    invsqrt = (
        U*(1/np.sqrt(eigen+ridge))
    )@U.T

    Z = [
        v@invsqrt for v in F
    ]

    Z0,Z1,Z2,ZA = Z

    R1 = Z1-Z1.mean(0)
    R2 = Z2-Z2.mean(0)

    Cshared = sym(
        R1.T@R2/n
    )

    difference = R1-R2

    Cnoise = sym(
        difference.T@difference/(2*n)
    )

    Ctotal = sym(
        Z0.T@Z0/n
    )

    Crel = relation_matrices(
        Z0,q_teacher
    )

    Hrel = normalize_matrix(Crel)

    Hnoise = normalize_matrix(Cnoise)

    Hshared = normalize_matrix(Cshared)

    Hreliable = (
        Hshared
        -NOISE_WEIGHT*Hnoise
    )

    Hjoint = (
        Hrel
        -NOISE_WEIGHT*Hnoise
    )

    width = min(WIDE_DIM,d)

    # 16 relation directions, followed by
    # the complementary information space.

    def hybrid_basis(first,second):

        U1 = leading_vectors(
            first,16
        )

        Q,_ = np.linalg.qr(
            U1,mode="complete"
        )

        complement = Q[:,16:]

        U2 = complement@leading_vectors(
            complement.T@second@complement,
            width-16
        )

        basis = np.column_stack(
            [U1,U2]
        )

        assert np.max(
            np.abs(
                basis.T@basis
                -np.eye(width)
            )
        )<1e-7

        return basis

    rng = np.random.default_rng(
        seed+82100
    )

    random_basis,_ = np.linalg.qr(
        rng.normal(size=(d,width)),
        mode="reduced"
    )

    bases = {
        "TripleWhitePCA":
            leading_vectors(Ctotal,width),

        "TripleReliable":
            leading_vectors(Hreliable,width),

        "TripleRelation":
            hybrid_basis(
                Hrel,Ctotal
            ),

        "TripleJoint":
            hybrid_basis(
                Hjoint,Hreliable
            ),

        "RandomDirection":
            random_basis
    }

    output = {}

    for name,basis in bases.items():

        V = basis[:,:OUTPUT_DIM]

        output[name] = [
            v@basis for v in Z
        ]

        DIRECTION82.append({
            "seed":seed,
            "method":name,
            "CandidateDim":d,
            "OutputDim":OUTPUT_DIM,
            "RelationRank":
                np.linalg.matrix_rank(
                    Crel,tol=1e-8
                ),
            "RelationEnergy":float(
                np.trace(V.T@Crel@V)
            ),
            "NoiseEnergy":float(
                np.trace(V.T@Cnoise@V)
            ),
            "SharedEnergy":float(
                np.trace(V.T@Cshared@V)
            )
        })

    return output


# ==========================================
# 9. Evaluation utilities
# ==========================================

def repeat_correlation(views):

    a = views[1][:,:OUTPUT_DIM]

    b = views[2][:,:OUTPUT_DIM]

    a = a-a.mean(0)
    b = b-b.mean(0)

    numerator = np.sum(a*b,axis=0)

    denominator = np.sqrt(
        np.sum(a*a,axis=0)
        *np.sum(b*b,axis=0)
    )

    corr = numerator/np.maximum(
        denominator,1e-12
    )

    return float(
        np.mean(np.clip(corr,-1,1))
    )


def pathology_metrics(truth,p):

    classes,y = np.unique(
        truth,return_inverse=True
    )

    assert len(classes)==K_NEW

    table = np.zeros(
        (K_NEW,K_NEW),
        dtype=np.int64
    )

    np.add.at(table,(y,p),1)

    ri,ci = linear_sum_assignment(
        -table
    )

    mapping = np.empty(
        K_NEW,dtype=int
    )

    mapping[ci] = ri

    mapped = mapping[p]

    f1 = f1_score(
        y,mapped,
        labels=np.arange(K_NEW),
        average=None,
        zero_division=0
    )

    rare = np.argsort(
        np.bincount(y,minlength=K_NEW),
        kind="stable"
    )[:5]

    return {
        "ARI":adjusted_rand_score(y,p),
        "NMI":normalized_mutual_info_score(y,p),
        "MacroF1":float(f1.mean()),
        "RareF1":float(f1[rare].mean()),
        "K":len(np.unique(p)),
        "MinSize":int(
            np.bincount(
                p,minlength=K_NEW
            ).min()
        )
    }


# ==========================================
# 10. Complete experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E82 SEED",seed,"=====",
            flush=True
        )

        ids,old_q,old_h = load_model(seed)

        verify_barcode_order(ids)

        XA,XB,XC = split_counts(X,seed)

        A0,A1,A2 = split_training_view(
            XA,seed
        )

        # ----------------------------------
        # A-only legacy baseline and teacher.
        # ----------------------------------

        legacy = make_features(
            XA,seed
        )["Multi"]

        assert legacy.shape==(
            len(ids),OUTPUT_DIM
        )

        teacher_feature = make_features(
            A0,seed
        )["Multi"]

        teacher_q,teacher_converged = (
            common_gmm(
                teacher_feature,seed
            )
        )

        print(
            "Teacher converged:",
            teacher_converged
        )

        # ----------------------------------
        # Shared molecular dictionary.
        # ----------------------------------

        features = make_molecular_views(
            A0,A1,A2,XA,seed
        )

        base = features["base"]

        # Graphs are constructed without
        # B, C or pathology labels.

        xy = spatial_coordinates(
            META,ids
        )

        Ws,_,_ = build_graph(xy)

        We = molecular_graph(
            features["log_nb"][0],
            GRAPH_K
        )

        Wf = molecular_graph(
            features["program_raw"][0],
            GRAPH_K
        )

        graph_audit(seed,{
            "Spatial":Ws,
            "Expression":We,
            "Program":Wf
        })

        Ps = lazy_operator(Ws)
        Pe = lazy_operator(We)
        Pf = lazy_operator(Wf)

        rng = np.random.default_rng(
            seed+82200
        )

        perm = rng.permutation(
            len(ids)
        )

        Pf_shuffle = (
            Pf[perm,:][:,perm].tocsr()
        )

        # ----------------------------------
        # Encoder ablations.
        # ----------------------------------

        representations = {}

        representations["LogNB"] = (
            fit_pca_views(
                features["log_nb"],
                OUTPUT_DIM,seed
            )
        )

        representations["Programs"] = (
            fit_pca_views(
                base,OUTPUT_DIM,seed
            )
        )

        graph_configs = [
            (
                "SpatialBands",
                [Ps],"Bands"
            ),
            (
                "DualBands",
                [Ps,Pe],"Bands"
            ),
            (
                "TripleSmooth",
                [Ps,Pe,Pf],"Smooth"
            ),
            (
                "TripleBands",
                [Ps,Pe,Pf],"Bands"
            ),
            (
                "ShuffleProgram",
                [Ps,Pe,Pf_shuffle],"Bands"
            )
        ]

        for name,operators,mode in graph_configs:

            dictionary = make_dictionary(
                base,operators,seed,mode
            )

            print(
                name,
                "dictionary shape:",
                dictionary[0].shape,
                flush=True
            )

            width = (
                WIDE_DIM
                if name=="TripleBands"
                else OUTPUT_DIM
            )

            representations[name] = (
                fit_pca_views(
                    dictionary,width,seed
                )
            )

            if name=="TripleBands":

                representations.update(
                    direction_views(
                        dictionary,
                        teacher_q,
                        seed
                    )
                )

        # ----------------------------------
        # Fit all models BEFORE introducing
        # B, C and pathology.
        # ----------------------------------

        saved = {}

        candidates = {
            "LegacyMulti":None,
            **representations
        }

        for name,views in candidates.items():

            t0 = time.perf_counter()

            if views is None:

                wide = legacy.copy()
                repeat = np.nan

            else:

                wide = np.asarray(
                    views[3],dtype=float
                )

                repeat = repeat_correlation(
                    views
                )

            assert wide.shape[0]==len(ids)

            z = wide[:,:OUTPUT_DIM]

            assert z.shape==(
                len(ids),OUTPUT_DIM
            )

            assert np.isfinite(z).all()

            q,converged = common_gmm(
                z,seed
            )

            p = q.argmax(1)

            elapsed = time.perf_counter()-t0

            saved[name] = {
                "prediction":p,
                "RepeatCorr":repeat,
                "Converged":converged,
                "WideDim":wide.shape[1],
                "GMMSeconds":elapsed
            }

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                embedding=z,
                wide_embedding=wide,
                raw_posterior=q,
                prediction=p
            )

            print(
                name,
                "K:",len(np.unique(p)),
                "repeat:",round(repeat,5),
                "converged:",converged,
                flush=True
            )

        np.savez_compressed(
            OUT/f"MolecularBasis_{seed}.npz",
            log_gene_index=features["log_genes"],
            nb_gene_index=features["nb_genes"],
            nmf_components=features["nmf_components"]
        )

        # ----------------------------------
        # Only now introduce B and C.
        # ----------------------------------

        FB = make_features(
            XB,seed+1
        )

        FC = make_features(
            XC,seed+2
        )

        kb = kernel_statistics(
            FB["RNA"]
        )

        kc = kernel_statistics(
            FC["RNA"]
        )

        truth = read_labels(ids)

        baseline = saved[
            "LegacyMulti"
        ]["prediction"]

        root = pathology_metrics(
            truth,baseline
        )

        B0 = float(
            kernel_score(baseline,kb)
        )

        C0 = float(
            kernel_score(baseline,kc)
        )

        for name,s in saved.items():

            p = s["prediction"]

            metrics = pathology_metrics(
                truth,p
            )

            B = float(kernel_score(p,kb))
            C = float(kernel_score(p,kc))

            ROWS82.append({
                "seed":seed,
                "method":name,
                **metrics,
                "DeltaARI":
                    metrics["ARI"]-root["ARI"],
                "B":B,
                "C":C,
                "DeltaB":B-B0,
                "DeltaC":C-C0,
                "RepeatCorr":s["RepeatCorr"],
                "Converged":s["Converged"],
                "WideDim":s["WideDim"],
                "GMMSeconds":s["GMMSeconds"]
            })

        pd.DataFrame(ROWS82).to_csv(
            OUT/"per_seed.csv",
            index=False
        )

        pd.DataFrame(GRAPH82).to_csv(
            OUT/"graph_audit.csv",
            index=False
        )

        pd.DataFrame(DIRECTION82).to_csv(
            OUT/"direction_audit.csv",
            index=False
        )


# ==========================================
# 11. Six-seed summaries
# ==========================================

df = pd.DataFrame(ROWS82)

df["Win"] = df.DeltaARI>1e-12
df["CWin"] = df.DeltaC>1e-12

summary = df.groupby("method").agg(
    Runs=("seed","nunique"),
    Converged=("Converged","sum"),
    Wins=("Win","sum"),
    CWins=("CWin","sum"),
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    DeltaARI=("DeltaARI","mean"),
    NMI=("NMI","mean"),
    MacroF1=("MacroF1","mean"),
    RareF1=("RareF1","mean"),
    B=("B","mean"),
    C=("C","mean"),
    DeltaB=("DeltaB","mean"),
    DeltaC=("DeltaC","mean"),
    RepeatCorr=("RepeatCorr","mean"),
    K=("K","min"),
    MinSize=("MinSize","min"),
    WideDim=("WideDim","min"),
    GMMSeconds=("GMMSeconds","mean")
).reset_index()

assert (summary.Runs==len(SEEDS)).all()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E82 RNA ENCODER =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(6).to_string(index=False)
)


# ==========================================
# 12. Exact paired ablations
# ==========================================

pairs = [
    ("LogNB","LegacyMulti"),
    ("Programs","LogNB"),
    ("SpatialBands","Programs"),
    ("DualBands","SpatialBands"),
    ("TripleBands","DualBands"),
    ("TripleBands","TripleSmooth"),
    ("TripleBands","ShuffleProgram"),
    ("TripleWhitePCA","TripleBands"),
    ("TripleReliable","TripleWhitePCA"),
    ("TripleRelation","TripleWhitePCA"),
    ("TripleJoint","TripleWhitePCA"),
    ("TripleJoint","TripleReliable"),
    ("TripleJoint","TripleRelation"),
    ("TripleJoint","RandomDirection")
]

effects = []

for real,control in pairs:

    a = df[df.method==real]
    b = df[df.method==control]

    pair = a.merge(
        b,on="seed",
        suffixes=("_real","_control"),
        validate="one_to_one"
    )

    pair["Real"] = real
    pair["Control"] = control

    for metric in [
        "ARI","NMI","MacroF1",
        "RareF1","B","C","RepeatCorr"
    ]:

        pair["Gain"+metric] = (
            pair[metric+"_real"]
            -pair[metric+"_control"]
        )

    pair["Win"] = pair.GainARI>1e-12

    effects.append(pair)

effects = pd.concat(
    effects,ignore_index=True
)

effects.to_csv(
    OUT/"paired_effects.csv",
    index=False
)

print("\n===== E82 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control"
    ]).agg(
        Runs=("seed","nunique"),
        GainARI=("GainARI","mean"),
        GainNMI=("GainNMI","mean"),
        GainMacroF1=("GainMacroF1","mean"),
        GainRareF1=("GainRareF1","mean"),
        GainB=("GainB","mean"),
        GainC=("GainC","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

print("\n===== E82 DIRECTION AUDIT =====")

print(
    pd.DataFrame(DIRECTION82)
    .groupby("method")[
        [
            "CandidateDim",
            "RelationRank",
            "RelationEnergy",
            "NoiseEnergy",
            "SharedEnergy"
        ]
    ].mean().round(6).to_string()
)

print("\n===== E82 GRAPH AUDIT =====")

print(
    pd.DataFrame(GRAPH82)
    .groupby("graph")[
        ["Edges","MeanDegree"]
    ].mean().round(6).to_string()
)

print("\nFinished:",OUT)
