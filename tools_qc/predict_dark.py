import csv, sys, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

FOLDER = Path(sys.argv[1]); OUT = sys.argv[2]
DARK_VAL_ANY, BLACK_VAL_MAX, BLACK_SAT_MAX, MAX_INK = 0.20, 0.35, 0.35, 0.10

def score(fname):
    bgr = cv2.imread(str(FOLDER / "tiles" / fname))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1] / 255.0; v = hsv[..., 2] / 255.0
    old = (v <= BLACK_VAL_MAX) & (s <= BLACK_SAT_MAX)
    new = old | (v <= DARK_VAL_ANY)
    return fname, float(old.mean()), float(new.mean())

if __name__ == "__main__":
    names = [r["tile_filename"] for r in csv.DictReader(open(FOLDER / "tiles.csv"))]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(score, names, chunksize=64))
    drop = [r for r in res if r[2] > MAX_INK]
    kept = sorted([r for r in res if r[2] <= MAX_INK], key=lambda r: -r[2])
    added = sum(1 for r in res if 0.001 < r[2] <= MAX_INK and r[1] <= 0.001)
    print(f"Tiles checked: {len(res)}")
    print(f"Predicted newly dropped by v5.4 (new dark > {MAX_INK}): {len(drop)}")
    print(f"Kept tiles that would newly get dark pixels inpainted: {added}")
    random.seed(0)
    rows = [("predicted DROPPED (random 10)", random.sample(drop, min(10, len(drop)))),
            ("KEPT but most dark-inpainted (top 10)", kept[:10])]
    S = 220; bands = []
    for title, sel in rows:
        band = np.full((S + 30, 10 * (S + 4) + 4, 3), 255, np.uint8)
        cv2.putText(band, f"{title}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        for i, (f, o, n) in enumerate(sel):
            img = cv2.resize(cv2.imread(str(FOLDER / "tiles" / f)), (S, S))
            cv2.putText(img, f"new {n:.2f}", (4, S - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            band[30:30 + S, 4 + i * (S + 4):4 + i * (S + 4) + S] = img
        bands.append(band)
    cv2.imwrite(OUT, np.vstack(bands))
    print("Saved", OUT)
