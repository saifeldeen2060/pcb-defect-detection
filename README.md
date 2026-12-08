# PCB Defect Detection (YOLOv8s)

Browser-based Printed Circuit Board (PCB) defect detector powered by a trained YOLOv8s model running **100% client-side** via ONNX Runtime Web — deployable for free on **GitHub Pages**.

## 1. Export Your Model to ONNX (One-Time Step)

Place your trained `best.pt` in this folder and run:

```bash
pip install ultralytics onnx
python export_onnx.py
```

This creates:
- `best.onnx` — browser-ready YOLOv8s model (640×640, opset 12)
- `labels.json` — exact defect class names extracted from `best.pt`

## 2. Test Locally

Because browsers block loading `.onnx` files over `file://`, start a quick local server:

```bash
python -m http.server 8000
```

Then open http://localhost:8000 and test with your PCB images.

## 3. Publish on GitHub Pages (Free)

```bash
git add index.html export_onnx.py best.onnx labels.json README.md .gitignore
git commit -m "Run YOLOv8s in-browser with ONNX for GitHub Pages"
git push origin main
```

Then in your GitHub repo go to **Settings → Pages → Build and deployment**:
- **Source**: `Deploy from a branch`
- **Branch**: `main` / `/ (root)` → **Save**

Your live website will be published at:
`https://saifeldeen2060.github.io/pcb-defect-detection/`
