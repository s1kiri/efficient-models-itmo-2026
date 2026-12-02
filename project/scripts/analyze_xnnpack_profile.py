"""Summarize native XNNPACK events and validate complete float output equivalence."""
import array
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/final/xnnpack-operator-profile'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def floats(path):
    result = array.array('f')
    result.frombytes(path.read_bytes())
    if sys.byteorder != 'little': result.byteswap()
    assert len(result) == 196608 and all(math.isfinite(x) for x in result)
    return result


def main():
    baseline = DATA / 'baseline-plain'
    reference = {(v, n): floats(baseline / f'{v}_{n}.f32')
                 for v in ('fp32', 'int8') for n in ('coffee', 'motorcycle')}
    conditions = {}
    for folder in sorted(DATA.iterdir()):
        if not (folder / 'timings.csv').exists(): continue
        with (folder / 'timings.csv').open() as f: rows = list(csv.DictReader(f))
        if not rows: continue
        with (folder / 'events.csv').open() as f: events = list(csv.DictReader(f))
        variants = {}
        for variant in ('fp32', 'int8'):
            measured = [float(x['wall_ms']) for x in rows if x['variant'] == variant]
            assert len(measured) == 10 and all(math.isfinite(x) and x > 0 for x in measured)
            groups = {'index': 0., 'group_norm': 0., 'reflection_pad': 0., 'xnnpack_delegate': 0., 'other_native': 0.}
            for entry in events:
                if entry['variant'] != variant: continue
                name = entry['name']
                if name == 'DELEGATE_CALL': group = 'xnnpack_delegate'
                elif name == 'native_call_index.Tensor_out': group = 'index'
                elif name == 'native_call_native_group_norm.out': group = 'group_norm'
                elif name == 'native_call_reflection_pad2d.out': group = 'reflection_pad'
                elif name.startswith('native_call_'): group = 'other_native'
                else: continue  # Exclude enclosing Method/OPERATOR events and nested delegate events.
                groups[group] += float(entry['ms']) / len(measured)
            quality = {}
            for name in ('coffee', 'motorcycle'):
                path = folder / f'{variant}_{name}.f32'
                a, b = reference[(variant, name)], floats(path)
                delta = [abs(float(x)-float(y)) for x, y in zip(a, b)]
                quality[name] = {'bit_exact': path.read_bytes() == (baseline / path.name).read_bytes(),
                                 'max_abs_raw_output': max(delta), 'mean_abs_raw_output': statistics.mean(delta),
                                 'sha256': sha(path)}
            variants[variant] = {'n': len(measured), 'p50_ms': statistics.median(measured),
                'mean_ms': statistics.mean(measured), 'p95_ms': sorted(measured)[math.ceil(.95*len(measured))-1],
                'operator_ms_per_forward': groups if events else None,
                'bit_exact_on_both_inputs': all(q['bit_exact'] for q in quality.values()),
                'output_comparison_to_original': quality}
        conditions[folder.name] = variants
    original = json.loads((ROOT / 'artifacts/mobile/experiment.json').read_text())
    result = {'schema_version': 1, 'purpose': __doc__, 'hardware': 'Apple M5, Mac17,3, 10 cores (4 performance / 6 efficiency), 16 GB',
        'runtime': 'ExecuTorch 1.5.1 Apple binaries / XNNPACK CPU', 'original_manifest': original,
        'protocol': {'warmups_per_variant': 5, 'paired_calls_per_variant': 10, 'inputs': ['coffee','motorcycle'],
                     'binding': 'Native C++ Module, Release -O3, same original mobile PTE files',
                     'scope': 'Forward including C++ output release, excluding input IO and output validation'},
        'conditions': conditions,
        'findings': {'main_mac_bottlenecks': ['Reflection padding decomposed into 40 generic index calls', '24 float GroupNorm calls'],
            'fp32_padding_control_bit_exact': conditions['padding-plain']['fp32']['bit_exact_on_both_inputs'],
            'int8_padding_control_bit_exact': conditions['padding-plain']['int8']['bit_exact_on_both_inputs'],
            'int8_control_is_clean_speed_comparison': False,
            'cross_device_gap_cause_established': False},
        'limitations': ['Short sequential diagnostic runs, not replacements for the primary 3x60 Swift benchmark',
            'Operator times are wall intervals; nested events excluded from group sums',
            'Only FP32 padding-control outputs match original byte for byte; INT8 outputs changed',
            'Control uses explicit edge/transform/backend export stages in addition to preserving padding',
            'ios-norm-traced runs the iOS GroupNorm CPU object on Mac with only its build-platform metadata retagged; this is not an iPhone measurement',
            'No matching iPhone operator trace, no core residency or clock trace; exact cross-device cause remains unknown'],
        'source_files': {str(p.relative_to(ROOT)): sha(p) for p in sorted(DATA.rglob('*'))
                         if p.is_file() and p.name != 'analysis.json'}}
    assert result['findings']['fp32_padding_control_bit_exact']
    assert not result['findings']['int8_padding_control_bit_exact']
    (DATA / 'analysis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result['findings'], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
