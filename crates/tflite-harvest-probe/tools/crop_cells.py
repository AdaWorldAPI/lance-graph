"""crop_cells.py TABLE.pgm TABLE.gt.json OUTDIR: one PGM per table cell plus gt.tsv.

The cell box comes from the ground-truth geometry (col_x, row_top, row_pitch).
Ruling lines (a row or column that is dark across most of the box) are
dropped, then the crop is tightened to the ink with a 4 px margin."""
import json, os, sys
import numpy as np
b = open(sys.argv[1], 'rb').read(); parts = b.split(maxsplit=4)
w, h = int(parts[1]), int(parts[2]); img = np.frombuffer(parts[4][:w*h], np.uint8).reshape(h, w)
g = json.load(open(sys.argv[2])); out = sys.argv[3]; os.makedirs(out, exist_ok=True)
xs = g['col_x'] + [g['width']]
rows = []
for r, cells in enumerate(g['cells']):
    y0 = g['row_top'] + r * g['row_pitch']; y1 = min(h, y0 + g['row_pitch'])
    for c, text in enumerate(cells):
        box = img[y0:y1, xs[c]:xs[c + 1]]
        ink = box < 128
        keep_r = ink.mean(1) < 0.6; keep_c = ink.mean(0) < 0.6
        ink = ink & keep_r[:, None] & keep_c[None, :]
        ys, xs_ = np.where(ink)
        if len(ys) == 0:
            continue
        a0, a1 = max(0, ys.min() - 4), min(box.shape[0], ys.max() + 5)
        b0, b1 = max(0, xs_.min() - 4), min(box.shape[1], xs_.max() + 5)
        crop = np.where(keep_r[a0:a1, None] & keep_c[None, b0:b1], box[a0:a1, b0:b1], 255).astype(np.uint8)
        stem = f"cell_r{r}c{c}"
        open(os.path.join(out, stem + '.pgm'), 'wb').write(b"P5 %d %d 255\n" % (crop.shape[1], crop.shape[0]) + crop.tobytes())
        rows.append(f"{stem}\t{text}\n")
open(os.path.join(out, 'gt.tsv'), 'w', encoding='utf-8').writelines(rows)
print(len(rows), 'cells')
