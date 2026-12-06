"""Extended BRCA1 ablation of the frozen SpatialCapacity implementation.
Run with the original E87 checkpoint directory and the packaged algorithm.
No annotation-based model selection. Historical state is used explicitly for
conditional interventions; A/B and rotated-basis variants refit upstream.
"""
from pathlib import Path
import argparse, importlib.util, json, time, traceback, hashlib
from datetime import datetime
from contextlib import contextmanager
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ap=argparse.ArgumentParser()
ap.add_argument('--algorithm',type=Path,required=True)
ap.add_argument('--reference',type=Path,required=True,help='Original E87 result folder containing config and model NPZs')
ap.add_argument('--out',type=Path,default=None)
ap.add_argument('--groups',nargs='+',choices=list('ABCDEFGH'),default=list('ABCDEFGH'))
ap.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
ap.add_argument('--repeats',type=int,default=10,help='Random permutations per seed')
ap.add_argument('--threads',type=int,default=4)
ap.add_argument('--resume',action='store_true')
ap.add_argument('--smoke',action='store_true',help='Only frozen full replay; no extended arms')
args=ap.parse_args()
assert args.repeats>=1 and len(set(args.seeds))==len(args.seeds)
ref=args.reference.resolve()
out=(args.out or Path('results/extended_ablation')/datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
out.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('frozen_spatialcapacity',args.algorithm.resolve())
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg=json.loads((ref/'config.json').read_text())
K=int(cfg['K']); assert K==20, 'This release is the BRCA1 K20 ablation, not a generic adapter.'
m.K=K; m.BUDGET=8*K; m.REL_BUDGET=K
X,ids,genes,pos,truth,valid,lab=m.load_data(Path(cfg['data']),K,cfg['label_column'])
G=m.read_embedding(Path(cfg['scgpt']),ids)
m.N=len(ids); m.M=m.N*(m.N-1)/2
assert m.N==3798
xy=pos[['pxl_col_in_fullres','pxl_row_in_fullres']].to_numpy(float)
lattice=np.column_stack([pos.array_col.to_numpy()/2.,pos.array_row.to_numpy()*np.sqrt(3)/2.])
m.lattice=lattice.copy(); m.W1=m.row_stochastic(m.radius_adjacency(1.01)); m.W3=m.row_stochastic(m.radius_adjacency(3.01))
W,_,_=m.build_graph(xy); W1,W3=m.W1,m.W3
protocol={'algorithm':str(args.algorithm.resolve()),'algorithm_sha256':hashlib.sha256(args.algorithm.read_bytes()).hexdigest(),'reference':str(ref),'config':cfg,'groups':args.groups,'seeds':args.seeds,'repeats':args.repeats,'threads':args.threads,'smoke':args.smoke}
if (out/'protocol.json').exists():
    assert args.resume and json.loads((out/'protocol.json').read_text())==protocol,'Existing output with different protocol; use a new directory.'
else: (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
(out/'arms').mkdir(exist_ok=True)
(out/'plot_data').mkdir(exist_ok=True)

@contextmanager
def settings(**kwargs):
    old={k:getattr(m,k) for k in kwargs}
    try:
        for k,v in kwargs.items(): setattr(m,k,v)
        yield
    finally:
        for k,v in old.items(): setattr(m,k,v)

def root(s):
    return dict(y=s['y'],qr=s['qr'],qh=s['qh'],base=m.fit(s['y'],s['qr'],s['cross_dims']),qs=s['ref_experts'])

def variant(RNA,hvg64,seed,views=('self','local','context','gradient'),reference='hybrid',whitening='within',spatial=None,rotation=False):
    a,b=(W1,W3) if spatial is None else spatial
    def mv(z):
        d={'self':z,'local':a@z,'context':b@z,'gradient':z-a@z}
        return m.combine(*(m.unit(d[v]) for v in views))
    z=mv(m.project(RNA,seed)); hv=mv(hvg64); sc=mv(m.project(G,seed))
    hybrid={'hybrid':lambda:m.combine(hv,sc),'hvg':lambda:hv,'scgpt':lambda:sc,'raw':lambda:z}[reference if reference in ('hybrid','hvg','scgpt','raw') else 'hybrid']()
    rp=m.nested_pca(z.astype(np.float64),seed); hp=m.nested_pca(hybrid.astype(np.float64),seed)
    qr=m.gmm_posterior(rp[:,:8],K,seed,5); qh=m.gmm_posterior(hp[:,:16],K,seed,5)
    qr=qr/qr.sum(1,keepdims=True); qh=qh/qh.sum(1,keepdims=True)
    if reference=='shuffle': qh=qh[np.random.default_rng(seed+1940).permutation(m.N)]
    if reference=='neutral': qh=np.full_like(qh,1/K)
    u=rp[:,:32]
    if whitening=='within': y=m.whiten(u,qr)
    else:
        u=u-u.mean(0); u=u/max(np.sqrt(np.mean(u*u)),1e-12)
        if whitening=='none': y=u
        elif whitening=='global': y=solve_triangular(np.linalg.cholesky(u.T@u/len(u)+m.REG*np.eye(32)),u.T,lower=True).T
        else: raise ValueError(whitening)
    if rotation:
        orth=np.linalg.qr(np.random.default_rng(seed+1987).normal(size=(32,32)))[0]; y=y@orth
    base,_,qs,_,_,_=m.crossbank(y,qr,qh,seed)
    return dict(y=y,qr=qr,qh=qh,base=base,qs=qs)

def replace_base(r,dims):
    assert sum(dims)==8*K and min(dims)>=4 and max(dims)<=32
    base=m.fit(r['y'],r['qr'],np.asarray(dims,int))
    return dict(r,base=base,qs=np.stack([m.align(base['q'],q) for q in r['qs']]))

def covariance(r,seed,name,style='reference',rank=20,uniform=True,side='Both',rep=0):
    base=r['base']; h=m.fixed_hybrid(r['qh'],base['q']); qs=r['qs']
    if side=='Both': C,g,bank,active=m.build_dictionary(r['y'],base)
    else:
        residual=[r['y']-base['W'][k] for k in range(K)]
        bank=m.covariance_bank(residual,base['q'],side=side)
        C=np.stack([(.5*(residual[k]@b['U'])**2*(1-1/b['v'])[None,:]-.5*np.log(b['v'])[None,:]).T for k,b in enumerate(bank)])
        g=np.stack([b['gain'] for b in bank]); active=np.stack([np.abs(b['v']-1)>1e-8 for b in bank])
    refs=(qs+h[None,:,:]).argmax(2)
    mask=np.zeros_like(active)
    if rank and style=='reference':
        with settings(REL_BUDGET=rank): mask,_=m.search(base,C,active,h,refs[:8],uniform,seed,name)
    elif rank:
        rng=np.random.default_rng(seed+70000+rep)
        assert rank==K and uniform
        for k in range(K):
            a=np.flatnonzero(active[k])
            if not len(a): continue
            j={'random':lambda:rng.choice(a),'likelihood':lambda:a[np.argmax(g[k,a])],'eigenvalue':lambda:a[np.argmax(bank[k]['s'][a])]}[style]()
            mask[k,j]=True
    raw=m.prob(m.apply_mask(base['logits'],C,mask)); hr=(raw+h)/2
    return raw,hr,mask

def correct(h,graph=W,anchor=1.,lam=.5,sequential=True,soft=False,floor_frac=.25,top=5,cap=200):
    order=np.argsort(-h,axis=1,kind='stable'); p0=order[:,0]; sizes=np.bincount(p0,minlength=K)
    floor=np.ceil(floor_frac*sizes).astype(int)
    if floor_frac>0: floor=np.maximum(1,floor)
    if sizes.min()==0 and floor_frac>0: return p0.copy(),False,0.,0
    allowed=np.zeros_like(h,dtype=bool); allowed[np.arange(m.N)[:,None],order[:,:top]]=True
    if not cap: return p0.copy(),True,0.,0
    with settings(BUDGETS=[0,cap]):
        path=m.correction_path(graph,h,p0,allowed,np.ones(m.N,bool),floor,anchor,lam,sequential,soft_vote=graph@h if soft else None)
    p=path[cap]; return p,True,float(m.energy(graph,h,p,anchor,lam)-m.energy(graph,h,p0,anchor,lam)),int((p!=p0).sum())

def pipeline(r,seed,work,style='reference',rank=20,uniform=True,side='Both',rep=0,final_reference='normal',budgets=None):
    work.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(work/'initial_capacity.npz',mask=r['base']['mask'],dimensions=r['base']['mask'].sum(1))
    raw,hr,cm=covariance(r,seed,work.name,style,rank,uniform,side,rep)
    q,h,mask,qh,order=m.grow(r['y'],r['base'],raw,hr,r['qs'],seed,work)
    if isinstance(final_reference,str) and final_reference=='raw': posterior=q[:,order]
    elif isinstance(final_reference,np.ndarray): posterior=(q[:,order]+m.align(h,final_reference))/2
    else: posterior=h
    p,ok,gain,flips=correct(posterior)
    result=dict(p=p,mask=mask[:, :],hr=posterior,raw=q,order=order,cov=int(cm.sum()),target_cov=rank,target_budget=15*K,ok=ok,gain=gain,flips=flips)
    if budgets is not None:
        # Replay actual original growth operations; no alternative optimization.
        raw0=m.normalize_q(raw); hr0=m.normalize_q(hr)
        mean=m.normalize_q(m.prob(r['base']['logits'])); bq=m.normalize_q(r['base']['q'])
        ix=m.align_columns(mean,bq); ix2=m.align_columns(raw0,mean)
        mm=r['base']['mask'][ix][ix2].copy(); o=m.align_columns(hr0,raw0)
        hh=m.normalize_q(2*hr0-raw0[:,o]); qq=raw0.copy()
        path=pd.read_csv(work/f'growth_{seed}.csv')
        saved={}
        def capture():
            budget=int(mm.sum())
            if budget in budgets:
                post=m.fuse(qq,hh,o); pp,okay,gg,ff=correct(post)
                saved[budget]=dict(p=pp,mask=mm.copy(),hr=post,raw=qq.copy(),order=o.copy(),cov=int(cm.sum()),target_cov=rank,target_budget=budget,ok=okay,gain=gg,flips=ff)
        capture()
        for row in path.iloc[1:].itertuples():
            k,j=int(row.component),int(row.direction)
            assert not mm[k,j]
            qq=m.add_direction(qq,r['y'],k,j,float(row.coefficient)); mm[k,j]=True; capture()
        assert np.array_equal(mm,mask) and np.max(np.abs(qq-q))<1e-8,'Growth trajectory replay mismatch'
        result['frontier']=saved
    return result

def checkpoint(s):
    return dict(p=s['prediction'],mask=s['grown_mask'],hr=s['grown_hr'],raw=s['grown_raw'],order=s['order'],cov=int(s['covariance_mask'].sum()),target_cov=20,target_budget=300,ok=True,gain=float(s['energy_gain']),flips=int((s['prediction']!=s['grown_hr'].argmax(1)).sum()))

def record(group,name,seed,rep,z,seconds,scope,work,budget=None):
    p=z['p']; d=z['mask'].sum(1); order=z['order']; dd=d[order]; sizes=np.bincount(p,minlength=K)
    score=m.score(truth,valid,p)
    complete=bool(z['ok'] and d.sum()==z['target_budget'] and z['cov']==z['target_cov'] and score['K']==K)
    row=dict(Group=group,Method=name,Seed=seed,Repeat=rep,Scope=scope,Status='Complete' if complete else 'Incomplete',**score,TargetBudget=z['target_budget'],MeanCoordinates=int(d.sum()),TargetCovarianceRank=z['target_cov'],CovarianceRank=z['cov'],DimStd=float(d.std()),MinDim=int(d.min()),MaxDim=int(d.max()),SpotDim=float((z['hr']@dd).mean()),AssignedSpotDim=float(dd[p].mean()),Flips=z['flips'],EnergyGain=z['gain'],Seconds=seconds,Small5=int((sizes<5).sum()),Small10=int((sizes<10).sum()))
    np.savez_compressed(work/'prediction.npz',barcode=ids,prediction=p,precorrection_posterior=z['hr'],raw_posterior=z['raw'],mean_mask=z['mask'],hr_to_raw=order,dimensions_hr=dd)
    pd.DataFrame({'component':np.arange(K),'dimension':dd,'size':sizes}).to_csv(work/'components.csv',index=False)
    return row

BUDGETS=list(range(160,301,20))
def arm(group,name,seed,fn,scope,rep=0):
    work=out/'arms'/group/name/f'{seed}_{rep}'; work.mkdir(parents=True,exist_ok=True)
    done=work/'result.json'
    if args.resume and done.exists() and json.loads(done.read_text()).get('Status')!='Failed': return
    t=time.perf_counter()
    try:
        z=fn(work)
        elapsed=time.perf_counter()-t
        row=record(group,name,seed,rep,z,elapsed,scope,work)
        if 'frontier' in z:
            rows=[]
            for b in BUDGETS:
                if b in z['frontier']:
                    sub=work/f'B{b}'; sub.mkdir(exist_ok=True)
                    rows.append(record('F',name,seed,rep,z['frontier'][b],np.nan,'Same growth path; runtime not separately measured',sub))
                else: rows.append(dict(Group='F',Method=name,Seed=seed,Repeat=rep,TargetBudget=b,Status='Unreached',Scope='Same growth path'))
            pd.DataFrame(rows).to_csv(work/'frontier.csv',index=False)
    except Exception as e:
        traceback.print_exc(); row=dict(Group=group,Method=name,Seed=seed,Repeat=rep,Scope=scope,Status='Failed',Error=repr(e),Seconds=time.perf_counter()-t)
    done.write_text(json.dumps(row,indent=2,allow_nan=True)); print('RESULT',row,flush=True)
    if name=='FullReplay': assert row['Status']=='Complete',row

def proportional(weights):
    # Continuous quota using min 4, max 32, sum 160; deterministic integer rounding.
    w=np.maximum(np.asarray(weights,float),0); w=w+max(w.max(),1.)*1e-12
    lo,hi=0.,1.
    while np.clip(hi*w,4,32).sum()<160: hi*=2
    for _ in range(80):
        mid=(lo+hi)/2
        if np.clip(mid*w,4,32).sum()<160: lo=mid
        else: hi=mid
    real=np.clip(hi*w,4,32); d=np.floor(real).astype(int)
    for k in np.argsort(-(real-d),kind='stable'):
        if d.sum()==160: break
        if d[k]<32: d[k]+=1
    assert d.sum()==160; return d

def bank_data(r,s,seed):
    dims=s['dynamic_dims']; pool=m.permutation_pool(dims,seed+36000+m.AVG); mass=r['qr'].mean(0)
    match=pool[np.argsort(np.abs(pool@mass-mass@dims))[:16]]
    cache={}
    def bank(ds):
        b=[]
        for d in ds:
            key=tuple(d)
            if key not in cache: cache[key]=m.fit_expert(r['y'],r['qr'],8,d)['posterior']
            q=cache[key]; b.append(dict(dims=d,Raw=q,HR=m.vote(r['qh'],q)))
        return b
    a,b=bank(pool[:32]),bank(match)
    other=bank(pool[32:64])
    ix,_=m.cross_select(a[:16],b,'HR')
    assert np.array_equal(a[ix]['dims'],s['cross_dims']),'CrossBank candidate selection replay mismatch'
    return a,b,other

def choose_bank(a,b,mode,head='HR'):
    if mode=='cross': return a[m.cross_select(a,b,head)[0]]['dims']
    if mode=='medoid':
        mat=m.agreement(a,a,head); np.fill_diagonal(mat,np.nan); return a[int(np.nanmean(mat,axis=1).argmax())]['dims']
    raise ValueError(mode)

def run_seed(seed,RNA,hvg64):
    with np.load(ref/f'model_{seed}.npz',allow_pickle=False) as f: s={k:f[k] for k in f.files}
    assert np.array_equal(ids,s['barcode'].astype(str))
    r=root(s); assert np.max(np.abs(r['base']['q']-s['base_posterior']))<1e-8; assert np.array_equal(r['base']['mask'],s['base_mask'])
    full=checkpoint(s)
    def replay(work):
        z=pipeline(r,seed,work,budgets=BUDGETS if 'F' in args.groups and not args.smoke else None)
        assert np.array_equal(z['p'],full['p']) and np.array_equal(z['mask'],full['mask']) and np.max(np.abs(z['hr']-full['hr']))<1e-8
        return z
    arm('Control','FullReplay',seed,replay,'Frozen upstream checkpoints; downstream refit')
    if args.smoke: return
    def execute(group,name,rr,**kw):
        arm(group,name,seed,lambda w:pipeline(rr(),seed,w,**kw),'Upstream refit' if group in 'ABH' else ('Conditional; excludes shared bank generation/selection time' if group=='D' else 'Conditional on frozen encoder/reference bank'))
    if 'A' in args.groups:
        allv=('self','local','context','gradient')
        variants={'SelfOnly':('self',),'NoLocal':('self','context','gradient'),'NoContext':('self','local','gradient'),'NoGradient':('self','local','context'),'SmoothOnly':('local','context'),'GradientOnly':('gradient',)}
        for name,v in variants.items(): execute('A',name,lambda v=v:variant(RNA,hvg64,seed,views=v))
        ix=np.random.default_rng(seed+1111).permutation(m.N)
        execute('A','ShuffledSpatialEncoder',lambda:variant(RNA,hvg64,seed,spatial=(W1[ix][:,ix],W3[ix][:,ix])))
        z=m.project(RNA,seed); _,nn=cKDTree(z).query(z,k=19)
        def expr(k):
            a=sp.csr_matrix((np.ones(m.N*k),(np.repeat(np.arange(m.N),k),nn[:,1:k+1].ravel())),shape=(m.N,m.N)); return m.row_stochastic(a.maximum(a.T))
        execute('A','ExpressionGraphEncoder',lambda:variant(RNA,hvg64,seed,spatial=(expr(6),expr(18))))
    if 'B' in args.groups:
        for name,rr in [('NoScGPT','hvg'),('ScGPTOnlyReference','scgpt'),('RawReference','raw'),('ShuffledReference','shuffle')]: execute('B',name,lambda rr=rr:variant(RNA,hvg64,seed,reference=rr))
        for name,ww in [('NoWhitening','none'),('GlobalWhitening','global')]: execute('B',name,lambda ww=ww:variant(RNA,hvg64,seed,whitening=ww))
        execute('B','NeutralReferenceAllStages',lambda:variant(RNA,hvg64,seed,reference='neutral'),final_reference='raw')
        execute('B','FinalReferenceOnly',lambda:variant(RNA,hvg64,seed,reference='neutral'),final_reference=r['qh'])
        def no_final(w):
            p,ok,g,f=correct(full['raw']); inverse=np.argsort(full['order']); return dict(full,p=inverse[p],hr=full['raw'][:,full['order']],ok=ok,gain=g,flips=f)
        arm('B','NoFinalHR',seed,no_final,'Final prediction intervention; frozen growth')
    if 'C' in args.groups or 'F' in args.groups:
        dims=s['cross_dims']; q=r['qr']; nk=q.sum(0); y=r['y']; mu=q.T@y/nk[:,None]
        ent=-(q*np.log(np.maximum(q,1e-12))).sum(0)/nk
        var=(q.T@(y*y)/nk[:,None]-mu**2).sum(1)
        reverse=np.empty_like(dims); reverse[np.argsort(dims,kind='stable')]=np.sort(dims)[::-1]
        controls={'Uniform8':np.full(K,8),'NativeDynamic':s['dynamic_dims'],'ReverseCapacity':reverse,'SizeProportional':proportional(nk),'EntropyProportional':proportional(ent),'VarianceProportional':proportional(var)}
        for name,d in controls.items():
            arm('C',name,seed,lambda w,d=d:pipeline(replace_base(r,d),seed,w,budgets=BUDGETS if 'F' in args.groups else None),'Fixed reference bank; refit mean capacity')
        rng=np.random.default_rng(seed+31000); seen={tuple(dims)}
        for rep in range(args.repeats):
            for _ in range(10000):
                d=rng.permutation(dims)
                if tuple(d) not in seen: seen.add(tuple(d)); break
            else: raise RuntimeError('Not enough distinct permutations for requested repetitions')
            arm('C','PermutedCapacity',seed,lambda w,d=d:pipeline(replace_base(r,d),seed,w,budgets=BUDGETS if 'F' in args.groups else None),'Same dimension multiset, shuffled allocation; fixed reference bank',rep)
        # Prefix support: use only first d coordinates throughout mean EM, then normal downstream.
        def prefix(w):
            original=m.parameters
            def params(stats,dims):
                nk,mu,_,_=stats; mask=np.arange(32)[None,:]<np.asarray(dims)[:,None]; return mu*mask,nk/nk.sum(),mask
            with settings(parameters=params): rr=replace_base(r,dims)
            return pipeline(rr,seed,w)
        arm('C','FixedPrefixSupport',seed,prefix,'Matched initial dimensions; fixed coordinate prefix; growth still adaptive')
    if 'D' in args.groups:
        bank_t=time.perf_counter(); a,b,other=bank_data(r,s,seed)
        bank_seconds=time.perf_counter()-bank_t
        a16,b16=a[:16],b
        _,orig_scores=m.cross_select(a16,b16,'HR')
        pd.DataFrame({'candidate':np.arange(16),'consensus':orig_scores,'dimensions':[json.dumps(t['dims'].tolist()) for t in a16],'shared_bank_generation_seconds':bank_seconds}).to_csv(out/'plot_data'/f'bank_selection_{seed}.csv',index=False)
        selectors={'SingleExpert':a[0]['dims'],'RawCrossBank':choose_bank(a[:16],b,'cross','Raw'),'Medoid':choose_bank(a[:16],b,'medoid'),'NoMassMatching':choose_bank(a[:16],other[:16],'cross'),'LikelihoodExpert':max(a[:16],key=lambda t:m.fit(r['y'],r['qr'],t['dims'])['ll'])['dims']}
        for count in (1,2,4,8,16,32): selectors[f'BankCandidates{count:02d}']=choose_bank(a[:count],b,'cross')
        for name,d in selectors.items(): execute('D',name,lambda d=d:replace_base(r,d))
        rng=np.random.default_rng(seed+45000)
        for rep,ix in enumerate(rng.choice(16,min(args.repeats,16),replace=False)):
            arm('D','RandomExpert',seed,lambda w,ix=ix:pipeline(replace_base(r,a[ix]['dims']),seed,w),'Random candidate from original 16; fixed later reference bank',rep)
    if 'E' in args.groups:
        for name,kw in [('NoCovariance',dict(rank=0)),('LikelihoodCov',dict(style='likelihood')),('LargestEigenvalue',dict(style='eigenvalue')),('ExpansionOnly',dict(side='Expand')),('ContractionOnly',dict(side='Contract')),('AdaptiveRank20',dict(uniform=False))]: execute('E',name,lambda:r,**kw)
        for rank in (10,40,80): execute('E',f'AdaptiveRank{rank}',lambda:r,rank=rank,uniform=False)
        for rep in range(args.repeats): arm('E','RandomCovDirection',seed,lambda w,rep=rep:pipeline(r,seed,w,style='random',rep=rep),'One random active covariance direction per component',rep)
    if 'G' in args.groups:
        def spatial(w,**kw):
            p,ok,g,f=correct(full['hr'],**kw); return dict(full,p=p,ok=ok,gain=g,flips=f)
        ix=np.random.default_rng(seed+62000).permutation(m.N)
        for name,kw in [('NoCorrection',dict(cap=0)),('FrozenNeighbors',dict(sequential=False)),('HardVoteSequential',dict(anchor=0.)),('SoftVote',dict(soft=True)),('ShuffledGraph',dict(graph=W[ix][:,ix])),('NoSurvival',dict(floor_frac=0.)),('StrongSurvival',dict(floor_frac=.75))]+[(f'Lambda{x}',dict(lam=x)) for x in (.1,.25,1.,2.)]+[(f'Cap{x}',dict(cap=x)) for x in (25,50,100)]+[(f'Top{x}',dict(top=x)) for x in (2,3,10,20)]+[(f'Floor{x}',dict(floor_frac=x)) for x in (.1,.5)]:
            arm('G',name,seed,lambda w,kw=kw:spatial(w,**kw),'Frozen grown posterior; spatial-only intervention')
        for radius in (1.05,1.6,2.1):
            pairs=cKDTree(xy).query_pairs(radius*np.median(cKDTree(xy).query(xy,k=2)[0][:,1]),output_type='ndarray')
            a=sp.csr_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=W.shape); a=a/max(float(a.sum(1).max()),1.)
            arm('G',f'Radius{radius}',seed,lambda w,a=a:spatial(w,graph=a),'Frozen grown posterior; radius graph')
    if 'H' in args.groups:
        for fraction in (.1,.25,.5,.75):
            def thin(w,fraction=fraction):
                counts=X.copy(); counts.data=np.random.default_rng(seed+80000+int(fraction*100)).binomial(counts.data.astype(np.int64),fraction).astype(np.float32); counts.eliminate_zeros()
                if (np.asarray(counts.sum(1)).ravel()==0).any(): raise ValueError('Thinning produced zero-UMI spots; fixed-spot protocol does not drop them')
                rr,hh,_,_=m.raw_features(counts)
                return pipeline(variant(rr,hh,seed),seed,w)
            arm('H',f'RawUMIThinning{fraction}_FixedScGPT',seed,thin,'Raw/HVG counts thinned; cached original scGPT unchanged; not a full lower-depth test')
        execute('H','RotatedLatentBasis',lambda:variant(RNA,hvg64,seed,rotation=True))
        spacing=np.median(cKDTree(xy).query(xy,k=2)[0][:,1]); noise=np.random.default_rng(seed+73000).normal(size=xy.shape)
        for scale in (.05,.1,.25,.5):
            graph,_,_=m.build_graph(xy+scale*spacing*noise)
            arm('H',f'JitterFinalGraph{scale}',seed,lambda w,graph=graph:dict(full,**dict(zip(('p','ok','gain','flips'),correct(full['hr'],graph=graph)))),'Final graph only; upstream spatial encoding unchanged')

def summarize():
    files=sorted((out/'arms').glob('*/*/*/result.json'))
    rows=[json.loads(p.read_text()) for p in files]
    for p in sorted((out/'arms').glob('*/*/*/frontier.csv')):
        rows.extend(pd.read_csv(p).to_dict('records'))
    df=pd.DataFrame(rows)
    if df.empty: return
    for col in ['ARI','NMI','AMI','MacroF1','RareF1','K','MinSize','MeanCoordinates','CovarianceRank','TargetBudget','DimStd','MinDim','MaxDim','SpotDim','AssignedSpotDim','Flips','EnergyGain','Seconds','Small5','Small10']:
        if col not in df: df[col]=np.nan
    df.to_csv(out/'per_run.csv',index=False)
    df[df.Status!='Complete'].to_csv(out/'incomplete_and_failed.csv',index=False)
    keys=['Group','Method','TargetBudget']
    # Give failed terminal runs their intended budget, without imputing metrics.
    df.loc[df.TargetBudget.isna() & (df.Group!='F'),'TargetBudget']=300
    df['Complete']=(df.Status=='Complete').astype(int)
    df['Observed']=(df.ARI.notna()).astype(int)
    metrics=['ARI','NMI','AMI','MacroF1','RareF1','MeanCoordinates','CovarianceRank','DimStd','SpotDim','AssignedSpotDim','Flips','EnergyGain','Seconds','Small5','Small10']
    ps=df.groupby(keys+['Seed'],dropna=False).agg(Attempts=('Repeat','size'),CompleteRuns=('Complete','sum'),ObservedRuns=('Observed','sum'),**{k:(k,'mean') for k in metrics},MinSize=('MinSize','min'),MinK=('K','min')).reset_index()
    # Each seed has one vote, even when ten controls were run.
    ps['AllComplete']=(ps.CompleteRuns==ps.Attempts)
    control=ps.loc[(ps.Group=='Control') & (ps.Method=='FullReplay'),['Seed','ARI','NMI','RareF1']].rename(columns={'ARI':'FullARI','NMI':'FullNMI','RareF1':'FullRareF1'})
    ps=ps.merge(control,on='Seed',how='left',validate='many_to_one')
    for k in ('ARI','NMI','RareF1'): ps['Loss'+k]=ps['Full'+k]-ps[k]
    # Frontier comparisons use Full at the SAME budget, not the 300-coordinate terminal.
    f=ps[ps.Group=='F']; fc=f[f.Method=='FullReplay'][['Seed','TargetBudget','ARI','NMI','RareF1']].rename(columns={k:'AtBudget'+k for k in ('ARI','NMI','RareF1')})
    if not fc.empty:
        ps=ps.merge(fc,on=['Seed','TargetBudget'],how='left',validate='many_to_one')
        for k in ('ARI','NMI','RareF1'):
            ix=ps.Group=='F'; ps.loc[ix,'Loss'+k]=ps.loc[ix,'AtBudget'+k]-ps.loc[ix,k]
    ps['FullWin']=np.where(ps.LossARI.notna(),(ps.LossARI>1e-12).astype(float),np.nan)
    ps.to_csv(out/'per_seed.csv',index=False)
    summary=ps.groupby(keys,dropna=False).agg(Seeds=('Seed','nunique'),Attempts=('Attempts','sum'),ObservedRuns=('ObservedRuns','sum'),CompleteRuns=('CompleteRuns','sum'),CompleteSeeds=('AllComplete','sum'),ARI_std=('ARI','std'),FullWins=('FullWin',lambda x:x.sum(min_count=1)),**{k:(k,'mean') for k in metrics+['LossARI','LossNMI','LossRareF1']},MinSize=('MinSize','min'),MinK=('MinK','min')).reset_index()
    summary['ValidComparison']=(summary.Seeds==len(args.seeds)) & (summary.Attempts==summary.CompleteRuns) & (summary.MinK==K)
    summary['CompletionRate']=summary.CompleteRuns/summary.Attempts
    summary.to_csv(out/'Table_All_Ablations.csv',index=False)
    complete_only=df[df.Status=='Complete'].groupby(keys+['Seed'],dropna=False)[metrics].mean().reset_index()
    complete_only.groupby(keys,dropna=False).agg(CompleteObservedSeeds=('Seed','nunique'),**{k:(k,'mean') for k in metrics}).reset_index().to_csv(out/'Table_CompleteCases_Exploratory.csv',index=False)
    names={'A':'RNA_Information','B':'Reference_Whitening','C':'Capacity_Allocation','D':'Expert_Selection','E':'Covariance_Directions','F':'Capacity_Frontier','G':'Spatial_Relations','H':'Robustness'}
    for group,name in names.items():
        sub=summary[summary.Group==group].copy()
        if group!='F' and not sub.empty: sub=pd.concat([summary[summary.Group=='Control'],sub],ignore_index=True)
        if not sub.empty: sub.sort_values(['TargetBudget','ARI'],ascending=[True,False]).to_csv(out/f'Table_{group}_{name}.csv',index=False)
    # Useful across budgets, only among complete comparisons from the F panel.
    frontier=summary[(summary.Group=='F') & summary.ValidComparison].copy()
    frontier['ParetoARI']=False
    for i,a in frontier.iterrows():
        dom=(frontier.MeanCoordinates<=a.MeanCoordinates)&(frontier.ARI>=a.ARI)&((frontier.MeanCoordinates<a.MeanCoordinates)|(frontier.ARI>a.ARI))
        frontier.loc[i,'ParetoARI']=not bool(dom.any())
    frontier.to_csv(out/'Table_Pareto_Valid.csv',index=False)
    # Small-component audit with annotation composition; labels never used for selection.
    small=[]
    for p in sorted((out/'arms').glob('*/*/*/prediction.npz')):
        group,name,tag=p.relative_to(out/'arms').parts[:3]
        if group not in ('Control','G'): continue
        seed,rep=map(int,tag.split('_'))
        with np.load(p,allow_pickle=False) as f: pred=f['prediction']; d=f['dimensions_hr']
        for k in range(K):
            size=int((pred==k).sum())
            if size>=10: continue
            labs=pd.Series(truth[(pred==k)&valid]).value_counts()
            small.append(dict(Group=group,Method=name,Seed=seed,Repeat=rep,Component=k,Size=size,Dimension=int(d[k]),Annotated=int(labs.sum()),DominantLabel=str(labs.index[0]) if len(labs) else '',Purity=float(labs.iloc[0]/labs.sum()) if len(labs) else np.nan,Composition=json.dumps({str(k):int(v) for k,v in labs.items()},ensure_ascii=False)))
    pd.DataFrame(small).to_csv(out/'Table_SmallComponent_Audit.csv',index=False)
    print('\n===== EXTENDED ABLATION TABLE =====',flush=True)
    print(summary[['Group','Method','TargetBudget','Seeds','CompleteRuns','Attempts','ARI','ARI_std','NMI','RareF1','LossARI','ValidComparison']].round(6).to_string(index=False),flush=True)
    print('Saved:',out,flush=True)

with threadpool_limits(limits=args.threads):
    RNA,hvg64,_,_=m.raw_features(X)
    for seed in args.seeds:
        print(f'===== EXTENDED SEED {seed} =====',flush=True)
        try:
            run_seed(seed,RNA,hvg64)
        finally:
            summarize()
    summarize()
