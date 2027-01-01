"""D5's faces test stimuli, rendered on the Mac. draw.py's fonts are the Mac's (Arial for the A and B
labels), as in the pilot, and the job has no Arial: the faces jobs (d5more) failed at their first image
(OSError: cannot open resource), before any model output. So the images are drawn here and shipped as data.
Unchanged: the pairs (experiments/suites/run_face_swaps.py pairs(400), its seed) and the drawing (faces.py pair_image).
Writes <out>/pairs.jsonl, <out>/img/<pair>_<AB|BA>.png and <out>/SHA256SUMS; faces_test.py --images <out> checks that
pairs.jsonl equals pairs(n) and reads the images.
Usage: python3 -I experiments/tasks/pictures/build_faces.py [--n 400] [--out data/d5faces]"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "experiments/suites") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/suites"))
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/core"))
import run_face_swaps as FT  # noqa: E402  (pairs(n), unchanged; torch is imported only in its main)
from faces import pair_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="data/d5faces")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    P = FT.pairs(a.n)
    (out / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in P))
    names = ["pairs.jsonl"]
    for p in P:
        for o, (fa, fb) in (("AB", (p["f1"], p["f2"])), ("BA", (p["f2"], p["f1"]))):
            n = f"img/{p['pair']:03d}_{o}.png"
            pair_image(fa, fb, p["style"]).save(out / n)
            names.append(n)
    sums = [f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}" for n in names]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"{len(P)} pairs, {len(names) - 1} images -> {out}")


if __name__ == "__main__":
    main()
