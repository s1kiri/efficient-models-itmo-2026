"""Validate retained measurements and derive every headline number without ML dependencies."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/final'


def read(path):
    return json.loads(path.read_text())


def stats(values):
    assert values and all(math.isfinite(v) and v > 0 for v in values)
    return {'n':len(values),'p50_ms':statistics.median(values),
            'p95_ms':sorted(values)[math.ceil(.95*len(values))-1],
            'mean_ms':statistics.mean(values)}


def analyze():
    phone=read(DATA/'iphone/report.json')
    runs=[read(DATA/f'mac-repeat-{i}/metrics.json') for i in range(1,4)]
    export=read(DATA/'mobile-export.json')
    visual=read(DATA/'visual-review.json')
    manifest=phone['manifest']
    assert phone['buildConfiguration']=='Release' and not phone['lowPowerMode']
    assert len(phone['trace'])==134
    assert len(set(manifest['calibration']))==4
    assert set(manifest['calibration']).isdisjoint(manifest['evaluation'])
    for run in runs:
        assert run['checkpoint_sha256']==manifest['checkpointSHA256']
        assert run['input_sha256']==manifest['inputSHA256']
        assert run['evaluation']==manifest['evaluation'] and run['calibration']==manifest['calibration']
        assert run['warmup']==20 and run['repeats']==60 and run['threads']==4
        assert run['mps_available'] and run['parameters']==2143552
        for v in run['variants'].values():
            st=stats(v['samples_ms'])
            assert st['n']==60
            assert abs(st['p50_ms']-v['p50_ms'])<=.000501
            assert abs(st['p95_ms']-v['p95_ms'])<=.000501
    for variant in ('fp32','int8'):
        trace=[x for x in phone['trace'] if x['phase']=='inference' and x['variant']==variant]
        assert [x['wallMS'] for x in trace]==phone[variant]['samplesMS']
        for key in ('p50','p95','mean'):
            assert abs(stats(phone[variant]['samplesMS'])[key+'_ms']-phone[variant][key+'MS'])<1e-8
        evidence=export['variants']['xnnpack_'+variant]
        assert manifest[variant]['sha256']==evidence['pte_sha256']
        assert manifest[variant]['bytes']==evidence['pte_bytes']
        assert manifest[variant]['int8Convolutions']==evidence['xnnpack_int8_convolutions']
        local=ROOT/f'ios/AnimeGANBenchmark/ExperimentResources/{variant}.pte'
        if local.exists():
            assert hashlib.sha256(local.read_bytes()).hexdigest()==manifest[variant]['sha256']
    with (DATA/'iphone/measurements.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==len(phone['trace'])
    for row,trace in zip(rows,phone['trace']):
        assert row['phase']==trace['phase'] and row['variant']==trace['variant']
        assert abs(float(row['wall_ms'])-trace['wallMS'])<1e-9
    state=ROOT/'artifacts/desktop/qnnpack-state.pt'
    if state.exists(): assert hashlib.sha256(state.read_bytes()).hexdigest()==visual['quantized_state_sha256']
    assert visual['weights_sha256']==manifest['checkpointSHA256'] and len(visual['images'])==12
    assert all(x['name'] not in manifest['calibration'] for x in visual['images'])
    pooled={name:stats([v for run in runs for v in run['variants'][name]['samples_ms']]) for name in runs[0]['variants']}
    mobile={name:stats(phone[name]['samplesMS']) for name in ('fp32','int8')}
    # Matched desktop experiment: exact mobile files, runtime release and Swift forward path.
    runtime=read(DATA/'mac-xnnpack/runtime.json')
    assert runtime['manifest']==manifest and len(runtime['runs'])==3
    for path,digest in runtime['sources'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    for path,digest in runtime['libraries'].items():
        if (ROOT/path).exists():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    native=[]
    for evidence in runtime['runs']:
        folder=ROOT/evidence['path']
        assert hashlib.sha256((folder/'report.json').read_bytes()).hexdigest()==evidence['report_sha256']
        run=read(folder/'report.json')
        assert run['manifest']==manifest and run['buildConfiguration']=='Release'
        assert not run['lowPowerMode'] and run['warmupsPerVariant']==phone['warmupsPerVariant']==5
        assert run['timingScope']==phone['timingScope'] and len(run['trace'])==134
        with (folder/'measurements.csv').open() as f: native_csv=list(csv.DictReader(f))
        assert len(native_csv)==len(run['trace'])
        for row,entry in zip(native_csv,run['trace']):
            assert row['phase']==entry['phase'] and row['variant']==entry['variant']
            assert abs(float(row['wall_ms'])-entry['wallMS'])<1e-9
        for variant in ('fp32','int8'):
            measured=[x for x in run['trace'] if x['phase']=='inference' and x['variant']==variant]
            assert [x['wallMS'] for x in measured]==run[variant]['samplesMS']
            assert len(measured)==60
            for key in ('p50','p95','mean'):
                assert abs(stats(run[variant]['samplesMS'])[key+'_ms']-run[variant][key+'MS'])<1e-8
        native.append(run)
    matched={name:stats([v for run in native for v in run[name]['samplesMS']]) for name in ('fp32','int8')}
    for variant in ('fp32','int8'):
        local=ROOT/'artifacts/mobile'/f'{variant}.pte'
        assert hashlib.sha256(local.read_bytes()).hexdigest()==manifest[variant]['sha256']
    cpu,gpu,quant=[pooled[k]['p50_ms'] for k in ('pytorch_cpu_fp32','pytorch_mps_fp32','desktop_qnnpack_int8')]
    p,q=[mobile[k]['p50_ms'] for k in ('fp32','int8')]
    size_factor=manifest['fp32']['bytes']/manifest['int8']['bytes']
    means={v:statistics.mean(x['processCPUTimeMS'] for x in phone['trace'] if x['phase']=='inference' and x['variant']==v) for v in ('fp32','int8')}
    profile=read(DATA/'cpu-profile.json') if (DATA/'cpu-profile.json').exists() else None
    human=read(DATA/'human-review.json') if (DATA/'human-review.json').exists() else None
    if human:
        assert human['participants']==len(human['reviewers'])
        assert len(human['votes'])==12*human['participants']
        for reviewer in human['reviewers']:
            votes=[v for v in human['votes'] if v['reviewer_id']==reviewer['id']]
            assert [v['image'] for v in votes]==[x['name'] for x in visual['images']]
            observed={k:sum(v['preferred_variant']==k for v in votes) for k in ('fp32','int8','tie')}
            assert observed=={k:human['counts_by_reviewer'][reviewer['id']].get(k,0) for k in observed}
        counts={v:0 for v in ('fp32','int8','tie')}
        for vote in human['votes']:
            assert set(vote['mapping'].values())=={'fp32','int8'}
            assert vote['choice'] in ('A','B','tie')
            result='tie' if vote['choice']=='tie' else vote['mapping'][vote['choice']]
            assert result==vote['preferred_variant']
            for label,variant in vote['mapping'].items():
                path=DATA/'visual-images'/variant/(vote['image']+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==vote['image_sha256'][label]
            counts[result]+=1
        assert counts==human['counts']
    summary={'mac':pooled,'mac_xnnpack':matched,'mac_xnnpack_run_medians':{v:[r[v]['p50MS'] for r in native] for v in ('fp32','int8')},
        'mac_xnnpack_quality':native[0]['samples'],
        'mac_xnnpack_thermal_states':sorted({x[k] for r in native for x in r['trace'] for k in ('thermalBefore','thermalAfter')}),
        'mac_xnnpack_thread_policy':runtime['thread_policy'],
        'iphone':mobile,'speedup':{'mac_int8':cpu/quant,'mac_gpu':cpu/gpu,'iphone_int8':p/q,'mac_xnnpack_int8':matched['fp32']['p50_ms']/matched['int8']['p50_ms']},
        'latency_reduction_percent':{'mac_int8':100*(1-quant/cpu),'iphone_int8':100*(1-q/p)},
        'model_bytes':{v:manifest[v]['bytes'] for v in ('fp32','int8')},'model_compression':size_factor,
        'model_size_reduction_percent':100*(1-1/size_factor),
        'iphone_process_cpu_mean_ms':means,'iphone_process_cpu_reduction_percent':100*(1-means['int8']/means['fp32']),
        'iphone_sampled_max_footprint_mib':max(x.get('processFootprintBytes',0) or 0 for x in phone['trace'])/1024**2,
        'iphone_drift_ms':{v:{'first10':statistics.mean(phone[v]['samplesMS'][:10]),'last10':statistics.mean(phone[v]['samplesMS'][-10:])} for v in ('fp32','int8')},
        'iphone_quality':phone['samples'],'mac12_quality':{'n':12,'mean_mae255':statistics.mean(x['quality']['mae_255'] for x in visual['images']),
            'psnr_range_db':[min(x['quality']['psnr_db'] for x in visual['images']),max(x['quality']['psnr_db'] for x in visual['images'])]},
        'expert_votes_present':bool(human) or any('vote' in sample for sample in phone['samples']),
        'iphone_expert_votes_present':any('vote' in sample for sample in phone['samples']),
        'mac_human_review':{'participants':human['participants'],'n':len(human['votes']),'n_scenes':12,'counts':counts,'counts_by_reviewer':human['counts_by_reviewer'],'reviewer_roles':[v['role'] for v in human['reviewers']]} if human else None,
        'checkpoint_sha256':manifest['checkpointSHA256'],
        'profile_shares_percent':{k:v['shares_percent'] for k,v in profile['variants'].items()} if profile else {},
        'limitations':['Two independent timing inputs, repeated calls are not independent scenes',
            'Single iPhone session; three Mac processes in each experiment', 'Four calibration images',
            'Primary Mac/iPhone comparison uses identical PTE files and ExecuTorch 1.5.1; actual thread counts not recorded',
            'Supplementary Mac QNNPACK differs from primary XNNPACK in PTQ/runtime',
            'Memory sampled with both models loaded; no per-model peak',
            'Mac QNNPACK operator profile and 12-scene A/B do not evaluate the primary per-channel XNNPACK pair',
            'Two informal reviewers on 12 shared Mac scenes; second answers relayed by author, no independent expert panel or iPhone votes' if human else 'No retained human expert votes'],
        'source_files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.rglob('*')) if p.is_file() and p.name not in ['summary.json','checksums.sha256']}}
    return summary


def main():
    d=analyze()
    (DATA/'summary.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    (DATA/'checksums.sha256').write_text(''.join(f'{sha}  {name}\n' for name,sha in d['source_files'].items()))
    print(json.dumps({k:d[k] for k in ['mac_xnnpack','mac','iphone','speedup','model_compression','profile_shares_percent','expert_votes_present']},indent=2))
    print('PASS: source hashes, matched checkpoint/inputs, JSON/CSV parity, percentiles and export evidence')

if __name__=='__main__':main()
