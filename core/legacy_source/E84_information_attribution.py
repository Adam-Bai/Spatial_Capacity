from pathlib import Path

src84 = Path("scripts/E83_rna_complement.py")
source84 = src84.read_text()

marker84 = "\nwith threadpool_limits(limits=4):\n"
assert source84.count(marker84) == 1

prefix84 = source84.split(marker84)[0].replace(
    "results/E83_rna_complement",
    "results/E84_information_attribution"
).replace(
    "results/E83_molecular_support",
    "results/E84_molecular_support"
).replace(
    "results/E83_spatial_support",
    "results/E84_spatial_support"
)

exec(compile(prefix84,str(src84),"exec"),globals())

E83 = Path(
    "results/E83_rna_complement/20261205_144914"
)

moves83 = pd.read_csv(E83/"moves.csv")

ROWS = []
TERMINAL = []

def evaluate(p, truth, kb, kc):

    return {
        "ARI": adjusted_rand_score(truth,p),
        "NMI": normalized_mutual_info_score(truth,p),
        "B": float(kernel_score(p,kb)),
        "C": float(kernel_score(p,kc))
    }

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print("\n===== E84 SEED",seed,"=====",flush=True)

        state = recover_training_state(seed)
        y = np.asarray(state["y"],dtype=float)

        ids,q0,W0,mask0 = load_capacity_model(seed,y)

        verify_barcode_order(ids)

        truth = read_labels(ids)

        kb = state.get("kb")

        if kb is None:
            kb = kernel_statistics(
                make_features(
                    state["XB"],seed+1
                )["RNA"]
            )

        kc = kernel_statistics(
            make_features(
                state["XC"],seed+2
            )["RNA"]
        )

        p0 = q0.argmax(1)

        root = evaluate(p0,truth,kb,kc)

        selected = moves83[moves83.seed==seed]

        for name,log in selected.groupby("method"):

            log = log.sort_values("step")

            with np.load(
                E83/f"{name}_{seed}.npz",
                allow_pickle=False
            ) as f:

                Y = f["embedding"]
                final_q = f["raw_posterior"]
                final_W = f["W"]
                final_mask = f["mask"].astype(bool)

                assert np.array_equal(
                    f["barcode"].astype(str),ids
                )

            assert np.allclose(
                Y[:,:32],y,
                atol=1e-8,rtol=1e-8
            )

            extra = Y.shape[1]-32

            W = np.pad(W0,((0,0),(0,extra)))
            mask = np.pad(mask0,((0,0),(0,extra)))

            L = np.log(np.maximum(q0,1e-300))
            q = q0.copy()

            for row in log.itertuples(index=False):

                k = int(row.cluster)
                r = int(row.removed)
                j = int(row.added)
                coef = float(row.coefficient)

                pre = q.argmax(1)

                deleted_coef = float(W[k,r])

                # Three counterfactual operations
                # from exactly the same state.

                delete = ("Delete",k,r,-1,0.)
                add = ("Add",k,-1,j,coef)
                swap = ("Swap",k,r,j,coef)

                Wd,Md,Ld,qd = apply_operation(
                    Y,W,mask,L,delete
                )

                Wa,Ma,La,qa = apply_operation(
                    Y,W,mask,L,add
                )

                Ws,Ms,Ls,qs = apply_operation(
                    Y,W,mask,L,swap
                )

                pd_ = qd.argmax(1)
                pa_ = qa.argmax(1)
                ps_ = qs.argmax(1)

                # Verify exact historical B gain.

                replay_gain = (
                    kernel_score(ps_,kb)
                    - kernel_score(pre,kb)
                )

                # Row-shuffled feature controls also
                # optimized the REAL B kernel in E83.

                assert abs(
                    replay_gain-float(row.GainB)
                )<1e-7

                assert np.sum(
                    ps_!=pre
                )==int(row.Flips)

                base = evaluate(
                    pre,truth,kb,kc
                )

                D = evaluate(
                    pd_,truth,kb,kc
                )

                A = evaluate(
                    pa_,truth,kb,kc
                )

                S = evaluate(
                    ps_,truth,kb,kc
                )

                record = {
                    "seed":seed,
                    "method":name,
                    "step":int(row.step),
                    "Removed":r,
                    "Added":j,
                    "RemovedCoef":abs(deleted_coef),
                    "AddedCoef":abs(coef),
                    "CoefRatio":
                        abs(coef)
                        /max(abs(deleted_coef),1e-12),
                    "DeleteFlips":np.sum(pd_!=pre),
                    "AddFlips":np.sum(pa_!=pre),
                    "SwapFlips":np.sum(ps_!=pre),
                    "NewConditionalFlips":
                        np.sum(ps_!=pd_)
                }

                for metric in ["ARI","NMI","B","C"]:

                    record["Delete_"+metric] = (
                        D[metric]-base[metric]
                    )

                    record["Add_"+metric] = (
                        A[metric]-base[metric]
                    )

                    record["Swap_"+metric] = (
                        S[metric]-base[metric]
                    )

                    record["NewGivenDelete_"+metric] = (
                        S[metric]-D[metric]
                    )

                ROWS.append(record)

                # Continue only along factual path.
                W,mask,L,q = Ws,Ms,Ls,qs

            # Verify the complete historical trajectory.

            assert np.allclose(
                q,final_q,atol=1e-8,rtol=1e-8
            )

            assert np.allclose(
                W,final_W,atol=1e-8,rtol=1e-8
            )

            assert np.array_equal(mask,final_mask)

            factual = q.argmax(1)

            # Remove all newly introduced RNA
            # coordinates from the final model.

            if extra:

                new_contribution = (
                    Y[:,32:] @ W[:,32:].T
                    -.5*np.sum(
                        W[:,32:]**2,axis=1
                    )[None,:]
                )

                no_new = softmax(
                    L-new_contribution,
                    axis=1
                ).argmax(1)

            else:

                no_new = factual.copy()

            F = evaluate(
                factual,truth,kb,kc
            )

            N = evaluate(
                no_new,truth,kb,kc
            )

            TERMINAL.append({
                "seed":seed,
                "method":name,
                "RootARI":root["ARI"],
                "FinalARI":F["ARI"],
                "NoNewARI":N["ARI"],
                "NoNewGain":N["ARI"]-root["ARI"],
                "NewGainARI":F["ARI"]-N["ARI"],
                "NewGainB":F["B"]-N["B"],
                "NewGainC":F["C"]-N["C"],
                "NewFlips":np.sum(factual!=no_new),
                "NewActive":mask[:,32:].sum()
            })

            print(
                name,
                "Full:",round(F["ARI"],6),
                "NoNew:",round(N["ARI"],6),
                "New gain:",
                round(F["ARI"]-N["ARI"],6),
                flush=True
            )

        pd.DataFrame(ROWS).to_csv(
            OUT/"operation_attribution.csv",
            index=False
        )

        pd.DataFrame(TERMINAL).to_csv(
            OUT/"terminal_attribution.csv",
            index=False
        )

df = pd.DataFrame(ROWS)
terminal = pd.DataFrame(TERMINAL)

for data in [df,terminal]:
    data["arm"] = data.method.str.replace(
        r"_\d+$","",regex=True
    )

# Average shuffle replicates inside each seed.

cols = [
    "RemovedCoef","AddedCoef","CoefRatio",
    "DeleteFlips","AddFlips","SwapFlips",
    "NewConditionalFlips",
    "Delete_ARI","Add_ARI","Swap_ARI",
    "NewGivenDelete_ARI",
    "NewGivenDelete_B",
    "NewGivenDelete_C"
]

op_summary = (
    df.groupby(["seed","arm"])[cols]
    .mean()
    .groupby("arm").mean()
)

print("\n===== E84 OPERATION ATTRIBUTION =====")
print(op_summary.round(8).to_string())

cols = [
    "RootARI","FinalARI","NoNewARI",
    "NoNewGain","NewGainARI",
    "NewGainB","NewGainC","NewFlips",
    "NewActive"
]

per_seed = terminal.groupby(
    ["seed","arm"]
)[cols].mean()

summary = per_seed.groupby("arm").mean()

summary["NewWins"] = (
    per_seed.NewGainARI>1e-12
).groupby("arm").sum()

print("\n===== E84 TERMINAL ATTRIBUTION =====")
print(summary.round(8).to_string())

summary.to_csv(
    OUT/"summary.csv"
)

print("\nFinished:",OUT)
