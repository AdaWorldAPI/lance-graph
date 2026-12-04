"""crop_lines.py PAGE.pgm OUTPREFIX N: crop the first N text lines by row darkness."""
import sys, numpy as np
b = open(sys.argv[1], 'rb').read(); parts = b.split(maxsplit=4)
w, h = int(parts[1]), int(parts[2]); img = np.frombuffer(parts[4][:w*h], np.uint8).reshape(h, w)
ink = (img < 128).sum(1); rows = ink > max(2, w // 200)
bands, start = [], None
for y, r in enumerate(rows):
    if r and start is None: start = y
    if not r and start is not None:
        if y - start >= 8: bands.append((start, y))
        start = None
# A band ends where the row ink count drops below the threshold, which cuts
# off rows holding only a full stop or descender tips. Grow each band until
# its rows hold no ink at all, but never past halfway to the next band.
any_ink = (img < 128).any(1)
grown = []
for k, (y0, y1) in enumerate(bands):
    lo = 0 if k == 0 else (bands[k - 1][1] + y0) // 2
    hi = h if k == len(bands) - 1 else (y1 + bands[k + 1][0]) // 2
    while y0 > lo and any_ink[y0 - 1]:
        y0 -= 1
    while y1 < hi and any_ink[y1]:
        y1 += 1
    grown.append((y0, y1))
for i, (y0, y1) in enumerate(grown[:int(sys.argv[3])]):
    y0, y1 = max(0, y0 - 4), min(h, y1 + 4)
    cols = np.where((img[y0:y1] < 128).any(0))[0]; x0, x1 = max(0, cols[0] - 4), min(w, cols[-1] + 5)
    crop = img[y0:y1, x0:x1]
    open(f"{sys.argv[2]}{i}.pgm", 'wb').write(b"P5 %d %d 255\n" % (crop.shape[1], crop.shape[0]) + crop.tobytes())
    print(f"{sys.argv[2]}{i}.pgm rows {y0}..{y1} cols {x0}..{x1}")
