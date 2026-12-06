#!/usr/bin/env python3
"""Collect actual Ubuntu results without modifying or rerunning experiments."""
from pathlib import Path
from datetime import datetime
import argparse, csv, json, tarfile, tempfile, shutil

HERE = Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, default=Path('/home/dell/jiaxing/bby/GSE213688'))
p.add_argument('--extended', type=Path, default=None)
p.add_argument('--out', type=Path, default=None)
p.add_argument('--compact-only', action='store_true', help='Keep large plot/model data on Ubuntu; only archive code and tables.')
p.add_argument('--with-inputs', action='store_true', help='Also include BRCA1 raw input directory and historical scGPT embedding in full archive (not model checkpoint).')
a=p.parse_args(); root=a.root.resolve(); out=(a.out or root/'publication').resolve(); out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((HERE/'core/config/manifest.json').read_text()); oldroot=Path(manifest['original_workspace'])
runs={k:root/Path(v).relative_to(oldroot) for k,v in manifest['source_runs'].items()}
runs['extended_ablation']=(a.extended or root/'results/extended_ablation/full_suite').resolve()
required={'full_model':['summary.csv','historical_replay.csv','config.json',*[f'model_{s}.npz' for s in (42,123,2026)]], 'ablation':['Table1_FullCount_Ablation.csv','Table2_FullCount_Baselines.csv','paired_results.csv'], 'efficiency':['Table_Efficiency.csv','Table_StageProfile.csv'], 'molecular_audit':['Table2_Ablations_MolecularSplit.csv','Table3_Capacity_Efficiency.csv','Table4_PairedEffects.csv','Table5_Pareto.csv'], 'extended_ablation':['Table_All_Ablations.csv','per_run.csv','per_seed.csv','protocol.json','Table_SmallComponent_Audit.csv','Table_CompleteCases_Exploratory.csv','Table_Pareto_Valid.csv','incomplete_and_failed.csv',*[f'Table_{g}_{n}.csv' for g,n in {'A':'RNA_Information','B':'Reference_Whitening','C':'Capacity_Allocation','D':'Expert_Selection','E':'Covariance_Directions','F':'Capacity_Frontier','G':'Spatial_Relations','H':'Robustness'}.items()]]}
for key,folder in runs.items():
    for name in required[key]:
        f=folder/name
        if not f.is_file(): raise SystemExit(f'Missing required file: {f}')
with (runs['extended_ablation']/'Table_All_Ablations.csv').open() as f: rows=list(csv.DictReader(f))
ctrl=[r for r in rows if r['Group']=='Control' and r['Method']=='FullReplay']
assert len(ctrl)==1 and abs(float(ctrl[0]['ARI'])-.731391)<1e-6 and int(ctrl[0]['CompleteRuns'])==3, 'Extended replay not verified'
assert set(r['Group'] for r in rows)==set('ABCDEFGH')|{'Control'}, 'Missing ablation group'
assert len(rows)==144, f'Unexpected experiment count {len(rows)}; use the original full_suite run.'
with (runs['full_model']/'historical_replay.csv').open() as f: replay=list(csv.DictReader(f))
assert len(replay)==12 and all(float(r['PartitionARI'])==1 and float(r['MaxPosteriorError'])<1e-5 for r in replay)
for seed in (42,123,2026):
    for mode in ('Full','Lite'):
        assert (runs['efficiency']/f'{mode}_{seed}'/'result.csv').is_file()
if not a.compact_only:
    assert any((runs['extended_ablation']/'arms').glob('*/*/*/prediction.npz')), 'Missing extended predictions'
    assert any((runs['extended_ablation']/'arms').glob('*/*/*/result.json')), 'Missing per-arm results'
stamp=datetime.now().strftime('%Y%m%d_%H%M%S'); name=f'SpatialCapacity_complete_{stamp}'
paths={k:str(v) for k,v in runs.items()}; print(json.dumps(paths,indent=2),flush=True)
with tempfile.TemporaryDirectory(prefix='spatialcapacity_',dir=out) as temp:
    stage=Path(temp)/name; shutil.copytree(HERE,stage,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    verified=stage/'verified_ubuntu_tables'; verified.mkdir()
    for key,folder in runs.items():
        target=verified/key; target.mkdir()
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in ('.csv','.json','.txt','.md','.tsv'):
                shutil.copy2(f,target/f.name)
    (stage/'archive_manifest.json').write_text(json.dumps({'source_runs':paths,'extended_conditions':len(rows),'extended_complete_conditions':sum(r['ValidComparison'].lower()=='true' for r in rows),'plot_data_in_compact':False,'raw_inputs_in_full':a.with_inputs and not a.compact_only,'note':'verified_ubuntu_tables contains original precision; console tables are provenance copies only.'},indent=2))
    compact=out/f'{name}_code_tables.tar.gz'
    with tarfile.open(compact,'w:gz') as t: t.add(stage,arcname=name)
    print('COMPACT:',compact,flush=True)
    if not a.compact_only:
        full=out/f'{name}_all_results.tar.gz'
        with tarfile.open(full,'w:gz') as t:
            t.add(stage,arcname=name)
            for key,folder in runs.items():
                print('Adding:',key,folder,flush=True)
                t.add(folder,arcname=f'{name}/ubuntu_results/{key}')
            # Keep core experiment relative paths usable on the original machine.
            for key,sub in [('full_model','full_count'),('ablation','ablation')]:
                t.add(runs[key],arcname=f'{name}/core/plot_data/{sub}')
            if a.with_inputs:
                for key in ('data','scgpt'):
                    src=root/Path(manifest['configuration'][key]).relative_to(oldroot)
                    if not src.exists(): raise FileNotFoundError(src)
                    t.add(src,arcname=f'{name}/inputs/{key}/{src.name}')
        print('FULL:',full,flush=True)
    print('No source files modified. Original plot data remains on Ubuntu.',flush=True)
