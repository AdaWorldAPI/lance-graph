"""EasyOCR's own pipeline (the `easyocr` package on PyTorch) on line crops.
usage: easyocr_reference.py [--float] MODEL_DIR OUT_DIR LINE.pgm...

Needs `pip install easyocr` (CPU PyTorch is enough); MODEL_DIR caches the
weights it downloads (craft_mlt_25k.pth, english_g2.pth). `--float` turns
off EasyOCR's default CPU quantization of the recognizer.
Writes e1_readtext.tsv (detector + recognizer), e2_recognize.tsv (recognizer on
the whole crop), and for E3 one uint8 [64, 800] file per line built from the
exact tensor EasyOCR's AlignCollate hands its recognizer (right-padded to 800
with the last column, as NormalizePAD pads), plus e3_inputs.txt."""
import os, sys
import numpy as np
import easyocr
from easyocr import recognition

float_model = sys.argv[1] == '--float'
args = sys.argv[2:] if float_model else sys.argv[1:]
model_dir, out, lines = args[0], args[1], args[2:]
os.makedirs(out, exist_ok=True)
captured = []
orig = recognition.AlignCollate.__call__
def capture(self, batch):
    t = orig(self, batch)
    captured.append(t.detach().cpu().numpy().copy())
    return t
recognition.AlignCollate.__call__ = capture

reader = easyocr.Reader(['en'], gpu=False, model_storage_directory=model_dir, download_enabled=True, verbose=False, quantize=not float_model)

def read_pgm(p):
    b = open(p, 'rb').read().split(maxsplit=4); w, h = int(b[1]), int(b[2])
    return np.frombuffer(b[4][:w*h], np.uint8).reshape(h, w).copy()

e1, e2, e3 = [], [], []
for p in lines:
    stem = os.path.splitext(os.path.basename(p))[0]
    img = read_pgm(p)
    r1 = reader.readtext(img, detail=1, paragraph=False)
    r1 = sorted(r1, key=lambda r: min(pt[0] for pt in r[0]))
    e1.append(f"{stem}\t{' '.join(r[1] for r in r1)}\n")
    captured.clear()
    r2 = reader.recognize(img, detail=1)
    e2.append(f"{stem}\t{' '.join(r[1] for r in r2)}\n")
    # The first AlignCollate call of recognize() is the plain pass (contrast
    # adjustment, when it triggers, is a second pass).
    t = captured[0][0, 0]  # [64, W] in [-1, 1]
    u8 = np.clip(np.rint((t * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    h, w = u8.shape
    full = np.empty((64, 800), np.uint8)
    full[:, :min(w, 800)] = u8[:, :800]
    if w < 800:
        full[:, w:] = u8[:, -1:]
    path = os.path.join(out, f"{stem}.e3.pgm")
    # 800x64 PGM: examples/recognize.rs then applies an identity resize.
    open(path, 'wb').write(b"P5 800 64 255\n" + full.tobytes())
    e3.append(f"{stem}\t{path}\t{w}\n")
open(os.path.join(out, 'e1_readtext.tsv'), 'w').writelines(e1)
open(os.path.join(out, 'e2_recognize.tsv'), 'w').writelines(e2)
open(os.path.join(out, 'e3_inputs.txt'), 'w').writelines(e3)
print(len(lines), 'lines; AlignCollate widths', sorted({int(l.split('\t')[2]) for l in e3})[:5], '...')
