"""Diagnostic export: preserve ReflectionPad2d instead of decomposing it to indexing."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.deps'))
import torch
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.lowered_backend_module import get_lowered_backend_modules
from model import Generator
from probe import demo_images, xnnpack_models, operator_name, is_int8_dequant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f'{v}.pte').exists() for v in ('fp32', 'int8')):
        raise SystemExit('Choose a fresh diagnostic directory')
    torch.set_num_threads(4)
    checkpoint = ROOT / 'assets/paprika.pt'
    manifest = json.loads((ROOT / 'artifacts/mobile/experiment.json').read_text())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest['checkpointSHA256']
    model = Generator().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    calibration, evaluation = demo_images(256)
    for name, image in evaluation:
        assert hashlib.sha256(image.numpy().astype('<f4').tobytes()).hexdigest() == manifest['inputSHA256'][name]
    records = {}
    for name, graph, options in xnnpack_models(model, [x for _, x in calibration]):
        variant = name.removeprefix('xnnpack_')
        exported = torch.export.export(graph, (calibration[0][1],))
        # Export initially expresses ReflectionPad2d as aten.pad(mode='reflect').
        # Make the actual padding op explicit before the core decomposition pass.
        replaced = 0
        for node in exported.graph.nodes:
            if node.op == 'call_function' and node.target == torch.ops.aten.pad.default:
                assert node.args[2] == 'reflect' and len(node.args[1]) == 4
                node.target = torch.ops.aten.reflection_pad2d.default
                node.args = node.args[:2]
                replaced += 1
        assert replaced == 20, (variant, replaced)
        exported.graph_module.recompile()
        # The combined partitioning API in this installed release ignores
        # compile_config.preserve_ops on a backend decomposition path. Use the
        # explicit public edge -> transform -> backend stages for this control.
        edge = to_edge(exported, compile_config=EdgeCompileConfig(
            preserve_ops=[torch.ops.aten.reflection_pad2d.default]))
        edge = edge.transform(options['transform_passes']).to_backend(options['partitioner'][0])
        program = edge.exported_program()
        delegates = [d for d in get_lowered_backend_modules(program.graph_module) if d.backend_id == 'XnnpackBackend']
        convolutions = [n for d in delegates for n in d.original_module.graph.nodes
                        if operator_name(n) in {'aten::convolution', 'aten::conv2d'}]
        quantized = sum(all(is_int8_dequant(a) for a in n.args[:2]) for n in convolutions)
        assert len(convolutions) == 25 and quantized == (25 if variant == 'int8' else 0)
        (output / f'{variant}-graph.txt').write_text(str(program.graph))
        path = output / f'{variant}.pte'
        with path.open('wb') as f: edge.to_executorch().write_to_file(f)
        records[variant] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': path.stat().st_size, 'xnnpack_convolutions': len(convolutions),
            'int8_convolutions': quantized, 'delegates': len(delegates),
            'remaining_ops': dict(Counter(str(n.target) for n in program.graph.nodes
                if n.op == 'call_function' and 'executorch_call_delegate' not in str(n.target)))}
        assert records[variant]['remaining_ops'].get('aten.reflection_pad2d.out') == 20
        assert not records[variant]['remaining_ops'].get('aten.index.Tensor_out')
        print(variant, records[variant], flush=True)
    (output / 'control.json').write_text(json.dumps({'purpose': __doc__,
        'original_manifest': manifest, 'variants': records}, indent=2) + '\n')
    for name in manifest['evaluation']:
        for suffix in ('f32', 'png'):
            (output / f'{name}.{suffix}').write_bytes((ROOT / 'artifacts/mobile' / f'{name}.{suffix}').read_bytes())


if __name__ == '__main__': main()
