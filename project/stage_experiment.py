"""Bundle the matched ExecuTorch models and held-out inputs for the iPhone experiment."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from probe import image_tensor


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=root / "runs/ios-xnnpack")
    args = parser.parse_args()

    metrics_path = args.run / "metrics.json"
    if not metrics_path.is_file():
        parser.error(f"export the XNNPACK pair first; missing {metrics_path}")
    metrics = json.loads(metrics_path.read_text())
    size = metrics["size"]
    evaluation = metrics["evaluation"]
    calibration = metrics["calibration"]
    if not 16 <= size <= 1024 or size % 4:
        parser.error("iPhone experiment size must be 16–1024 and divisible by four")
    if (not evaluation or not calibration or len(set(evaluation)) != len(evaluation)
            or len(set(calibration)) != len(calibration)
            or set(evaluation) & set(calibration)):
        parser.error("the experiment requires distinct, held-out evaluation frames")
    if any(Path(name).name != name or name in (".", "..") for name in evaluation):
        parser.error("invalid sample filename")

    manifest = {"model": "AnimeGANv2 Paprika", "backend": "ExecuTorch 1.5.1 / XNNPACK CPU",
                "inputSize": size, "checkpointSHA256": metrics.get("checkpoint_sha256"),
                "calibration": calibration, "evaluation": evaluation}
    if not manifest["checkpointSHA256"]:
        parser.error("re-export the pair to capture the checkpoint hash")

    models = {}
    for precision in ("fp32", "int8"):
        name = f"xnnpack_{precision}"
        source = args.run / f"{name}.pte"
        evidence = metrics["variants"].get(name)
        if not source.is_file() or not evidence or not evidence.get("xnnpack_convolutions"):
            parser.error(f"missing XNNPACK export or convolution evidence: {name}")
        count = evidence.get("xnnpack_int8_convolutions", 0)
        if (precision == "int8") != (count > 0):
            parser.error(f"unexpected INT8 convolution coverage for {name}: {count}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != evidence.get("pte_sha256"):
            parser.error(f"{source.name} differs from the exported artifact")
        models[precision] = source
        manifest[precision] = {"bytes": source.stat().st_size, "sha256": digest,
                               "xnnpackConvolutions": evidence["xnnpack_convolutions"],
                               "int8Convolutions": count}

    frames = {}
    for name in evaluation:
        source = args.run / f"{name}_input.png"
        with Image.open(source) as image:
            if image.size != (size, size) or image.mode != "RGB":
                parser.error(f"expected RGB {size}×{size}: {source}")
            frames[name] = source, image_tensor(image, size).numpy().astype("<f4", copy=False).tobytes()
    manifest["inputSHA256"] = {name: hashlib.sha256(tensor).hexdigest() for name, (_, tensor) in frames.items()}

    resources = root / "ios/AnimeGANBenchmark/ExperimentResources"
    resources.mkdir(parents=True, exist_ok=True)
    for precision, source in models.items():
        shutil.copyfile(source, resources / f"{precision}.pte")
    for name, (source, tensor) in frames.items():
        (resources / f"{name}.f32").write_bytes(tensor)
        shutil.copyfile(source, resources / f"{name}.png")
    (resources / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Staged the pair and {len(evaluation)} held-out frames in {resources}")


if __name__ == "__main__":
    main()
