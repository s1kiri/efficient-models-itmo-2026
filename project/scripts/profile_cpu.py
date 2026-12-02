"""Diagnostic CPU attribution. Not a replacement for uninstrumented latency data."""
import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import Generator
from probe import demo_images, desktop_int8


def category(name):
    if name.startswith('quantized::conv'): return 'INT8 convolution'
    if name in ('aten::_slow_conv2d_forward','aten::slow_conv_dilated2d','aten::_convolution','aten::convolution','aten::conv2d','aten::mkldnn_convolution','aten::thnn_conv2d','aten::_nnpack_spatial_convolution'): return 'FP32 convolution'
    if 'group_norm' in name: return 'GroupNorm'
    if name.startswith('aten::quantize') or name == 'aten::dequantize': return 'Quantize / dequantize'
    if 'reflection_pad' in name or 'pad' in name: return 'Padding'
    if 'upsample' in name: return 'Resize'
    if 'leaky_relu' in name or 'tanh' in name or name in ('aten::add','aten::add_','quantized::add'): return 'Activation / residual'
    return 'Other'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--iterations',type=int,default=10)
    ap.add_argument('--output',type=Path,default=ROOT/'results/final/cpu-profile.json')
    args=ap.parse_args()
    torch.set_num_threads(4)
    model=Generator().eval()
    weights=ROOT/'assets/paprika.pt'
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        calibration,evaluation=demo_images(256)
        quantized,_=desktop_int8(model,[x for _,x in calibration])
        state=ROOT/'artifacts/desktop/qnnpack-state.pt'
        quantized.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
        result={'purpose':'diagnostic PyTorch CPU operator attribution on Mac; instrumented self CPU time, not iPhone operator timing',
                'system':platform.platform(),'torch':str(torch.__version__),'threads':4,'iterations':args.iterations,
                'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
                'quantized_state_sha256':hashlib.sha256(state.read_bytes()).hexdigest(),'variants':{}}
        for name,network in [('fp32',model),('int8_qnnpack',quantized)]:
            for i in range(20):network(evaluation[i%len(evaluation)][1])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                for i in range(args.iterations): network(evaluation[i%len(evaluation)][1])
            ops=sorted([{'operator':event.key,'self_cpu_us':event.self_cpu_time_total,'calls':event.count,'category':category(event.key)}
                        for event in prof.key_averages()],key=lambda x:-x['self_cpu_us'])
            groups=defaultdict(float)
            for op in ops:groups[op['category']]+=op['self_cpu_us']
            total=sum(groups.values())
            result['variants'][name]={'total_self_cpu_us':total,'groups':dict(groups),
                'shares_percent':{k:100*v/total for k,v in groups.items()},'operators':ops}
            print(name,result['variants'][name]['shares_percent'],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
