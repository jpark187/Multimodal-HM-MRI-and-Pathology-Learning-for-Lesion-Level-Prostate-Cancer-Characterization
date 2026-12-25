#!/bin/bash
# status_v7.sh — running jobs, finished slides, failures, feature files.
cd "$(dirname "$0")" || exit 1
source ./config.sh

echo "== Running / queued =="
squeue -u "$USER" -o "%.18i %.12j %.8T %.10M %R" 2>/dev/null | grep -E "JOBID|tiles_v7|features"

ACTIVE=$(squeue -h -u "$USER" -n tiles_v7 -o "%F" 2>/dev/null | sort -u)
echo; echo "== Latest progress per running slide =="
for j in $ACTIVE; do
  for f in logs/tiles_v7_${j}_*.out; do
    [ -e "$f" ] || continue
    grep -q "^Finished at" "$f" && continue
    task=$(grep -m1 "^Task" "$f" | cut -d' ' -f2-6)
    prog=$(grep "Progress:" "$f" | tail -1 | sed 's/^ *//')
    echo "  $task  ${prog:-starting...}"
  done
done

echo; echo "== Finished slides (${TILE_PX}px_${TILE_UM}um) =="
find "$OUT_DIR/summaries" -name "*.json" 2>/dev/null | python3 <(cat << 'PY'
import json, sys
rows = [json.load(open(p.strip())) for p in sys.stdin if p.strip()]
tot = 0
for r in sorted(rows, key=lambda r: (r["patient_id"], r["slide_name"])):
    c = r.get("counts", {})
    tot += r.get("tfrecord_tiles", 0) or 0
    print("  %s  %-26s v%-4s ok=%6d  low_tissue=%5d  ink=%4d  pen=%4d  margin=%4d  tfrecord=%-6s %5.1f min" % (
        r["patient_id"], r["slide_name"], r.get("version", "?"), c.get("ok", 0), c.get("low_tissue", 0),
        c.get("too_much_ink", 0), c.get("too_much_pen", 0), c.get("margin_ink", 0),
        r.get("tfrecord_tiles", "-"), r.get("seconds", 0) / 60.0))
print("  -- %d slides done, %d tiles in tfrecords" % (len(rows), tot))
PY
)

LATEST=$(ls logs/tiles_v7_*.out 2>/dev/null | sed -E 's/.*tiles_v7_([0-9]+)_.*/\1/' | sort -n | tail -1)
echo; echo "== Failed slides in latest run ${LATEST:+($LATEST)} =="
[ -n "$LATEST" ] && grep -l -E "exit code [1-9]|  ERROR" logs/tiles_v7_${LATEST}_*.out 2>/dev/null | while read -r f; do
  echo "  $f: $(grep -m1 -E 'ERROR' "$f" | sed 's/^ *//' | cut -c1-150)"
done

echo; echo "== Feature files =="
for d in "$OUT_DIR"/features/*/; do
  [ -d "$d" ] && echo "  $(basename "$d"): $(ls "$d"*.pt 2>/dev/null | wc -l) slides"
done
echo "  storage: $(du -sh "$OUT_DIR" 2>/dev/null | cut -f1) total in $OUT_DIR"
