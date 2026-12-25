import os, re, sys, glob, collections
ALL = os.environ.get("ALL") == "1"
WANT = sys.argv[2:]                      # patient numbers, e.g. 03 04 107
OUTFILE = sys.argv[1]
DATA = "<DATA_DIR>/Histopathology_data"
Y = "<TILING_DIR>"
qc = {l.strip().lstrip("\ufeff") for l in open("qc_slides.txt", encoding="utf-8", errors="ignore") if l.strip()}
done = {os.path.basename(f)[:-5] for f in glob.glob(f"{Y}/path_v7/coords/*/*.json")}
excl = {os.path.basename(f)[:-5] for f in glob.glob(f"{Y}/path_v7_excluded/coords/*/*.json")}
want = {w.lstrip("0") for w in WANT}
rows, notes, not_qc, flag, found = [], [], [], [], set()
for folder in sorted(os.listdir(DATA)):
    m = re.fullmatch(r"<case_prefix>_<protocol>-(\d+)", folder)           # space, underscore or hyphen
    if not m or m.group(1).lstrip("0") not in want: continue
    found.add(m.group(1).lstrip("0"))
    pid = f"<case_prefix>_<protocol>-{m.group(1)}"; pdir = os.path.join(DATA, folder)
    if not os.access(pdir, os.R_OK | os.X_OK): notes.append(f"{pid}: folder not readable"); continue
    vsis = sorted(f for f in glob.glob(os.path.join(pdir, "*.vsi")) if "overview" not in os.path.basename(f).lower())
    if not vsis: notes.append(f"{pid}: no .vsi files"); continue
    accs = collections.Counter(re.match(r"(S\d+-\d+)", os.path.basename(f)).group(1) for f in vsis if re.match(r"S\d+-\d+", os.path.basename(f)))
    main_acc = accs.most_common(1)[0][0] if accs else None
    seen = {}
    for f in vsis:
        stem = os.path.basename(f)[:-4]; name = re.sub(r"\s+", "_", stem); comp = os.path.join(pdir, f"_{stem}_")
        if name in done or name in excl: continue
        if not os.access(f, os.R_OK): notes.append(f"{pid}: {stem} - .vsi not readable (permissions)"); continue
        if not os.path.isdir(comp): notes.append(f"{pid}: {stem} - no image data folder"); continue
        if not os.access(comp, os.R_OK | os.X_OK): notes.append(f"{pid}: {stem} - image data folder not readable"); continue
        if not any(fs for _, _, fs in os.walk(comp)): notes.append(f"{pid}: {stem} - image data folder EMPTY"); continue
        if name in seen: notes.append(f"{pid}: {stem} - duplicate of {seen[name]}, skipped"); continue
        seen[name] = stem
        if stem.lower().endswith(".vsi") or (main_acc and not stem.startswith(main_acc)) or re.search(r"epe|unmarked|recut", stem, re.I):
            flag.append(f"{pid}: {stem}")
        (rows if (ALL or name in qc or stem in qc) else not_qc).append((folder, stem, pid))
with open(OUTFILE, "w") as fh:
    for r in rows: fh.write("\t".join(r) + "\n")
c = collections.Counter(r[2] for r in rows)
print(f"{len(rows)} QC-listed slides from {len(c)} patients -> {OUTFILE}")
for p, k in sorted(c.items()): print(f"  {p}: {k}")
print("patient folders NOT FOUND:", sorted(want - found, key=int) or "none")
print(f"\nnot in QC list (not included): {len(not_qc)}"); [print("  ", r[2], r[1]) for r in not_qc]
print(f"\nskipped: {len(notes)}"); [print("  " + x) for x in notes]
print(f"\nnames to check by eye: {len(flag)}"); [print("  " + x) for x in flag]
