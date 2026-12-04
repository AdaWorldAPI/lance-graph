"""Score OCR lanes against ground truth: CER per lane, error overlap, votes.

usage: python3 -I tools/score_lanes.py GT.tsv PADDLE_DIR LANE=FILE.tsv [LANE=FILE.tsv ...]

GT.tsv and every lane file are `stem<TAB>text` per line. PADDLE_DIR is the
output of `tract-harvest-probe/tools/paddle_lines.py` after
`examples/paddle_recognize.rs` ran: the polyfill logits (`*.ours.f32`) and the
ONNX Runtime logits (`*.ort.f32`) are both decoded, compared and added as
lanes `paddle` and `paddle_ort`.

CER = (sum of Levenshtein edits) / (sum of ground-truth characters).
"""
import os
import sys

import numpy as np


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read_tsv(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            continue
        stem, _, text = line.partition("\t")
        rows[stem] = text
    return rows


def paddle_lanes(pdir, stems):
    classes = [l.rstrip("\n") for l in open(os.path.join(pdir, "classes.txt"), encoding="utf-8")]
    classes = classes[: len(classes) - (classes[-1] == "")] if classes and classes[-1] == "" else classes

    def decode(logits):
        c = logits.shape[1]
        assert c == len(classes) + 2, (c, len(classes))
        out, prev = [], 0
        for best in logits.argmax(axis=1):
            if best != prev and best != 0:
                out.append(" " if best == c - 1 else classes[best - 1])
            prev = best
        return "".join(out)

    ours, ref, parity = {}, {}, []
    for s in stems:
        a = np.fromfile(os.path.join(pdir, f"{s}.ours.f32"), "<f4")
        b = np.fromfile(os.path.join(pdir, f"{s}.ort.f32"), "<f4")
        c = len(classes) + 2
        a, b = a.reshape(-1, c), b.reshape(-1, c)
        assert np.isfinite(a).all() and np.isfinite(b).all(), s
        parity.append((s, float(np.abs(a - b).max()), int((a.argmax(1) == b.argmax(1)).sum()), a.shape[0]))
        ours[s], ref[s] = decode(a), decode(b)
    return ours, ref, parity


def main():
    gt = read_tsv(sys.argv[1])
    stems = sorted(gt, key=lambda s: tuple(int(p) if p.isdigit() else p for p in s.replace("_", " ").split()))
    lanes = {}
    if sys.argv[2] != "-":
        p, r, parity = paddle_lanes(sys.argv[2], stems)
        lanes["paddle"], lanes["paddle_ort"] = p, r
        worst = max(parity, key=lambda t: t[1])
        argmax_ok = sum(t[2] for t in parity)
        steps = sum(t[3] for t in parity)
        print(f"paddle polyfill vs ORT: max |logit diff| {worst[1]:.3e} (line {worst[0]}); argmax equal {argmax_ok}/{steps} steps; "
              f"decoded text equal {sum(p[s] == r[s] for s in stems)}/{len(stems)} lines")
    for arg in sys.argv[3:]:
        name, _, path = arg.partition("=")
        lanes[name] = read_tsv(path)
    total = sum(len(gt[s]) for s in stems)
    print(f"\n{len(stems)} lines, {total} ground-truth characters\n")
    print(f"{'lane':<16}{'CER':>8}{'edits':>8}{'exact lines':>14}")
    wrong = {}
    for name, rows in lanes.items():
        edits = [lev(rows.get(s, ""), gt[s]) for s in stems]
        wrong[name] = {s for s, e in zip(stems, edits) if e}
        print(f"{name:<16}{sum(edits) / total:>8.4f}{sum(edits):>8}{len(stems) - len(wrong[name]):>9}/{len(stems)}")

    core = [n for n in lanes if n != "paddle_ort"]
    print("\nlines wrong in both (rows x columns):")
    print(" " * 16 + "".join(f"{n:>16}" for n in core))
    for a in core:
        print(f"{a:<16}" + "".join(f"{len(wrong[a] & wrong[b]):>16}" for b in core))
    names = [n for n in core if n != "tesseract_dict"] if "tesseract_dict" in core else core
    three = [n for n in names][:3]
    if len(three) == 3:
        all_wrong = set.intersection(*(wrong[n] for n in three))
        print(f"\n{three}: lines wrong in all three: {len(all_wrong)}; best-of-three (oracle) exact lines: {len(stems) - len(all_wrong)}/{len(stems)}")
        # Oracle-free line vote: a text two lanes agree on wins; otherwise the first lane.
        voted, agree = {}, 0
        for s in stems:
            texts = [lanes[n].get(s, "") for n in three]
            pick = next((t for t in texts if texts.count(t) >= 2), None)
            agree += pick is not None
            voted[s] = pick if pick is not None else texts[0]
        e = sum(lev(voted[s], gt[s]) for s in stems)
        print(f"line vote (two of three agree, else {three[0]}): agreement on {agree}/{len(stems)} lines; CER {e / total:.4f}, "
              f"exact {sum(voted[s] == gt[s] for s in stems)}/{len(stems)}")
    print("\nper-line errors (stem | ground truth | lanes that differ):")
    for s in stems:
        bad = [(n, lanes[n].get(s, "")) for n in core if lanes[n].get(s, "") != gt[s]]
        if bad:
            print(f"  {s} | {gt[s]!r} | " + "; ".join(f"{n}={t!r}" for n, t in bad))


if __name__ == "__main__":
    main()
