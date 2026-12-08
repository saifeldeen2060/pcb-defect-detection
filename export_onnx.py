"""Export YOLOv8s weights (best.pt or best.torchscript) to browser-ready best.onnx + labels.json."""

import inspect
import json
from pathlib import Path
import torch

BASE_DIR = Path(__file__).parent
PT_PATH = BASE_DIR / "best.pt"
TS_PATH = BASE_DIR / "best.torchscript"
ONNX_TARGET = BASE_DIR / "best.onnx"
LABELS_PATH = BASE_DIR / "labels.json"


def save_labels(names) -> None:
    if isinstance(names, dict):
        labels = [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
    else:
        labels = list(names)
    LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Saved {len(labels)} class label(s) to {LABELS_PATH.name}: {labels}")


def export_from_pt() -> None:
    from ultralytics import YOLO

    print(f"Loading {PT_PATH.name} ...")
    model = YOLO(str(PT_PATH), task="detect")
    save_labels(model.names)

    print("Exporting to ONNX (imgsz=640, opset=12) ...")
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=640,
            opset=12,
            dynamic=False,
            simplify=False,
        )
    )
    if exported_path.resolve() != ONNX_TARGET.resolve():
        exported_path.replace(ONNX_TARGET)


def export_from_torchscript() -> None:
    print(f"Loading {TS_PATH.name} ...")
    extra_files = {"config.txt": ""}
    ts_model = torch.jit.load(str(TS_PATH), map_location="cpu", _extra_files=extra_files)
    ts_model.eval()

    imgsz = 640
    names = None
    raw_cfg = extra_files.get("config.txt", "")
    if raw_cfg:
        try:
            cfg = json.loads(raw_cfg.decode("utf-8") if isinstance(raw_cfg, bytes) else raw_cfg)
            if "names" in cfg:
                names = cfg["names"]
            if "imgsz" in cfg:
                val = cfg["imgsz"]
                imgsz = int(val[0] if isinstance(val, (list, tuple)) else val)
        except Exception as exc:
            print(f"Note: could not parse embedded config.txt ({exc})")

    if names is None:
        from ultralytics import YOLO
        names = YOLO(str(TS_PATH), task="detect").names

    save_labels(names)

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        sample_out = ts_model(dummy)
        if isinstance(sample_out, (tuple, list)):
            sample_out = sample_out[0]
        print(f"Verified model output shape: {tuple(sample_out.shape)} (input 1x3x{imgsz}x{imgsz})")

    print(f"Exporting {TS_PATH.name} -> {ONNX_TARGET.name} (opset=12) ...")
    export_kwargs = dict(
        opset_version=12,
        input_names=["images"],
        output_names=["output0"],
        do_constant_folding=True,
    )
    # PyTorch 2.9+ defaults to dynamo=True, which does not accept TorchScript modules
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(ts_model, dummy, str(ONNX_TARGET), **export_kwargs)


def main() -> None:
    if PT_PATH.exists():
        export_from_pt()
    elif TS_PATH.exists():
        export_from_torchscript()
    else:
        found = [p.name for p in BASE_DIR.iterdir() if p.suffix.lower() in {".pt", ".pth", ".torchscript", ".onnx"}]
        raise SystemExit(
            f"Could not find best.pt or best.torchscript in {BASE_DIR}.\n"
            f"Model files found here: {found or 'none'}"
        )

    size_mb = ONNX_TARGET.stat().st_size / (1024 * 1024)
    print(f"Done! Created {ONNX_TARGET.name} ({size_mb:.1f} MB) and {LABELS_PATH.name}.")
    if size_mb >= 95:
        print("WARNING: best.onnx is close to GitHub's 100 MB file limit.")


if __name__ == "__main__":
    main()
