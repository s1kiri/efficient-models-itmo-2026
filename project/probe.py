import argparse
import copy
import hashlib
import json
import math
import platform
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageOps

from model import Generator


def image_tensor(image, size):
    image = ImageOps.fit(image.convert("RGB"), (size, size), Image.Resampling.BICUBIC)
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(size, size, 3).permute(2, 0, 1).contiguous().float().div(127.5).sub(1).unsqueeze(0)


def save_image(tensor, path):
    pixels = tensor.squeeze(0).detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().byte()
    pixels = pixels.permute(1, 2, 0).contiguous().numpy()
    Image.fromarray(pixels).save(path)


def load_images(paths, size):
    for path in paths:
        with Image.open(path) as image:
            yield path.stem, image_tensor(ImageOps.exif_transpose(image), size)


def demo_images(size):
    from skimage import data

    def read(samples):
        return [(sample.__name__, image_tensor(Image.fromarray(sample()), size)) for sample in samples]

    calibration = read((data.astronaut, data.chelsea, data.rocket, data.camera))
    evaluation = read((data.coffee,))
    evaluation.append(("motorcycle", image_tensor(Image.fromarray(data.stereo_motorcycle()[0]), size)))
    return calibration, evaluation


def benchmark(forward, inputs, warmup, repeats, synchronize=lambda: None):
    for index in range(warmup):
        forward(inputs[index % len(inputs)])
    synchronize()
    timings = []
    for index in range(repeats):
        started = time.perf_counter()
        forward(inputs[index % len(inputs)])
        synchronize()
        timings.append((time.perf_counter() - started) * 1000)
    return {
        "p50_ms": round(statistics.median(timings), 3),
        "p95_ms": round(sorted(timings)[math.ceil(0.95 * repeats) - 1], 3),
        "mean_ms": statistics.mean(timings),
        "min_ms": min(timings),
        "max_ms": max(timings),
        "samples_ms": timings,
        "input_indices": [index % len(inputs) for index in range(repeats)],
    }


def quality(expected, actual):
    error = (expected.clamp(-1, 1) - actual.clamp(-1, 1)) / 2
    mse = error.square().mean().item()
    return {
        "mae_255": round(error.abs().mean().item() * 255, 3),
        "psnr_db": round(-10 * math.log10(mse), 3) if mse else None,
    }


def desktop_int8(model, calibration):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = "qnnpack"
    prepared = prepare_fx(copy.deepcopy(model), get_default_qconfig_mapping("qnnpack"), (calibration[0],))
    for image in calibration:
        prepared(image)
    quantized = convert_fx(prepared)
    operators = Counter(
        type(module).__name__
        for module in quantized.modules()
        if ".quantized." in type(module).__module__
    )
    return quantized, dict(operators)


def xnnpack_models(model, calibration):
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer,
        get_symmetric_quantization_config,
    )
    from executorch.backends.xnnpack.utils.configs import get_transform_passes
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    def options():
        return {"partitioner": [XnnpackPartitioner()], "transform_passes": get_transform_passes()}

    yield "xnnpack_fp32", model, options()
    example = (calibration[0],)
    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(torch.export.export(model, example).module(), quantizer)
    for image in calibration:
        prepared(image)
    yield "xnnpack_int8", convert_pt2e(prepared), options()


def mobile_models(model, calibration, output, use_xnnpack):
    from executorch.exir import to_edge_transform_and_lower
    from executorch.exir.lowered_backend_module import get_lowered_backend_modules

    variants = xnnpack_models(model, calibration) if use_xnnpack else [("portable_fp32", model, {})]
    for name, graph, options in variants:
        exported = torch.export.export(graph, (calibration[0],))
        edge = to_edge_transform_and_lower(exported, **options)
        program = edge.exported_program()
        nodes = list(program.graph.nodes)
        delegates = [module for module in get_lowered_backend_modules(program.graph_module)
                     if module.backend_id == "XnnpackBackend"]
        convolutions = [node for module in delegates for node in module.original_module.graph.nodes
                        if operator_name(node) in {"aten::convolution", "aten::conv2d"}]
        int8_convolutions = sum(all(is_int8_dequant(arg) for arg in node.args[:2]) for node in convolutions)
        if use_xnnpack and not convolutions:
            raise RuntimeError(f"{name} did not delegate any partition to XNNPACK")
        if name == "xnnpack_int8" and not int8_convolutions:
            raise RuntimeError("No XNNPACK convolution has both INT8 activations and INT8 weights")
        path = output / f"{name}.pte"
        with path.open("wb") as file:
            edge.to_executorch().write_to_file(file)
        yield name, path, {
            "delegated_partitions": len(delegates),
            "xnnpack_convolutions": len(convolutions),
            "xnnpack_int8_convolutions": int8_convolutions,
            "pte_bytes": path.stat().st_size,
            "pte_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "remaining_ops": dict(Counter(
                str(node.target) for node in nodes
                if node.op == "call_function" and "executorch_call_delegate" not in str(node.target)
            )),
        }


def operator_name(node):
    return getattr(getattr(node.target, "_schema", None), "name", "")


def is_int8_dequant(value):
    if not isinstance(value, torch.fx.Node):
        return False
    name = operator_name(value)
    if name.startswith("quantized_decomposed::dequantize_per_"):
        return any(arg in (torch.int8, torch.uint8) for arg in value.args if isinstance(arg, torch.dtype))
    if name in {"aten::permute_copy", "aten::_to_dim_order_copy", "aten::view_copy", "aten::clone"}:
        return is_int8_dequant(value.args[0])
    return False


def main():
    parser = argparse.ArgumentParser(description="Benchmark one AnimeGANv2 checkpoint on a Mac.")
    parser.add_argument("--weights", type=Path, default=Path("assets/paprika.pt"))
    parser.add_argument("--calibration", type=Path, nargs="+")
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("runs/probe"))
    parser.add_argument("--quantization", choices=("none", "desktop", "executorch"), default="none")
    parser.add_argument("--portable", action="store_true", help="also export and run ExecuTorch FP32 without a delegate")
    parser.add_argument("--export-only", action="store_true", help="export .pte files without invoking the Python runtime")
    parser.add_argument("--require-mps", action="store_true", help="fail if the GPU is unavailable in this process")
    args = parser.parse_args()
    if args.require_mps and not torch.backends.mps.is_available():
        parser.error("Metal/MPS is unavailable in this process. Run this command from the macOS Terminal.")
    if bool(args.calibration) != bool(args.images):
        parser.error("pass both --calibration and --images, or use the bundled skimage samples")
    if args.size < 16 or args.size % 4 or min(args.threads, args.repeats) < 1 or args.warmup < 0:
        parser.error("size must be at least 16 and divisible by 4, threads/repeats positive, warmup nonnegative")
    if args.export_only and not (args.portable or args.quantization == "executorch"):
        parser.error("--export-only requires --portable or --quantization executorch")
    if args.portable and args.quantization == "executorch":
        parser.error("--portable and --quantization executorch are separate export paths")

    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.images:
        calibration = list(load_images(args.calibration, args.size))
        evaluation = list(load_images(args.images, args.size))
    else:
        calibration, evaluation = demo_images(args.size)
    names = [name for name, _ in calibration + evaluation]
    if len(set(names)) != len(names):
        parser.error("use distinct file stems for calibration and evaluation images")
    calibration_pixels = {image.numpy().tobytes() for _, image in calibration}
    if any(image.numpy().tobytes() in calibration_pixels for _, image in evaluation):
        parser.error("calibration and evaluation images must have different pixels after preprocessing")
    inputs = [image for _, image in evaluation]

    model = Generator().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    results = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "system": platform.platform(), "torch": str(torch.__version__), "threads": args.threads,
        "size": args.size, "warmup": args.warmup, "repeats": args.repeats,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "weights_bytes": args.weights.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "calibration": [name for name, _ in calibration],
        "evaluation": [name for name, _ in evaluation],
        "input_sha256": {name: hashlib.sha256(image.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
                         for name, image in evaluation},
        "mps_available": torch.backends.mps.is_available(),
        "timing_scope": "Model forward only; MPS synchronized before timing and at each call end; prepared inputs already on device",
        "variants": {},
    }

    def save_results():
        (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    def record(name, forward, metadata=None, synchronize=lambda: None):
        entry = benchmark(forward, inputs, args.warmup, args.repeats, synchronize)
        if metadata:
            entry.update(metadata)
        entry["quality"] = {}
        for (sample, image), expected in zip(evaluation, references):
            actual = forward(image).detach().cpu().clone()
            save_image(actual, args.output / f"{sample}_{name}.png")
            entry["quality"][sample] = quality(expected, actual)
        results["variants"][name] = entry
        save_results()
        print(name, {"p50_ms": entry["p50_ms"], "p95_ms": entry["p95_ms"]}, flush=True)

    with torch.no_grad():
        references = [model(image) for image in inputs]
        for sample, image in evaluation:
            save_image(image, args.output / f"{sample}_input.png")
        record("pytorch_cpu_fp32", model)
        if results["mps_available"]:
            gpu = copy.deepcopy(model).to("mps")
            gpu_inputs = {id(image): image.to("mps") for image in inputs}
            record("pytorch_mps_fp32", lambda image: gpu(gpu_inputs[id(image)]), synchronize=torch.mps.synchronize)
        if args.quantization == "desktop":
            quantized, operators = desktop_int8(model, [image for _, image in calibration])
            path = args.output / "desktop_qnnpack_state.pt"
            torch.save(quantized.state_dict(), path)
            record("desktop_qnnpack_int8", quantized, {"quantized_modules": operators, "state_bytes": path.stat().st_size})
        if args.portable or args.quantization == "executorch":
            for name, path, metadata in mobile_models(
                model, [image for _, image in calibration], args.output, args.quantization == "executorch"
            ):
                if args.export_only:
                    results["variants"][name] = metadata
                    save_results()
                    print(f"{name} exported to {path}", flush=True)
                    continue

                from executorch.runtime import Runtime

                program = Runtime.get().load_program(str(path))
                method = program.load_method("forward")
                record(name, lambda image: method.execute([image])[0], metadata)


if __name__ == "__main__":
    main()
