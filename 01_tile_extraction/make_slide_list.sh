#!/bin/bash
# make_slide_list.sh — build a slide table (patient<TAB>slide) for submit_v5.sh
#
#   bash make_slide_list.sh slides_test.txt <case_id>          # one patient
#   bash make_slide_list.sh slides_mine.txt <case_id> <case_id>
#   bash make_slide_list.sh slides_all.txt --all                 # every patient
#   bash make_slide_list.sh slides_part.txt --file my_patients.txt
#
# Keeps only slides in QC_LIST and skips unreadable files (both reported).
cd "$(dirname "$0")" || exit 1
source ./config.sh

OUT="$1"; shift
if [ -z "$OUT" ] || [ $# -eq 0 ]; then
  sed -n '2,8p' "$0"; exit 1
fi

if [ "$1" == "--all" ]; then
  PATIENTS=$(ls "$DATA_DIR")
elif [ "$1" == "--file" ]; then
  PATIENTS=$(tr -d '\r' < "$2")
else
  PATIENTS="$*"
fi

QC=""
if [ -n "$QC_LIST" ] && [ -f "$QC_LIST" ]; then
  QC=$(tr -d '\r' < "$QC_LIST" | sed 's/^\xEF\xBB\xBF//; s/[[:space:]]*$//')
else
  echo "WARNING: QC_LIST not found ($QC_LIST) — keeping all slides" >&2
fi

: > "$OUT"
n_keep=0; n_qc=0; n_unread=0
for P in $PATIENTS; do
  [[ " $EXCLUDE_PATIENTS " == *" $P "* ]] && continue
  [ -d "$DATA_DIR/$P" ] || { echo "skip $P: no such folder" >&2; continue; }
  for f in "$DATA_DIR/$P"/*.vsi; do
    [ -e "$f" ] || continue
    s=$(basename "$f" .vsi)
    [[ $s == *_Overview ]] && continue
    if [ -n "$QC" ] && ! grep -qxF "$s" <<< "$QC"; then
      echo "not in QC list: $P / $s" >&2; n_qc=$((n_qc + 1)); continue
    fi
    if [ ! -r "$f" ]; then
      echo "unreadable:     $P / $s" >&2; n_unread=$((n_unread + 1)); continue
    fi
    printf "%s\t%s\n" "$P" "$s" >> "$OUT"
    n_keep=$((n_keep + 1))
  done
done

echo "Wrote $OUT: $n_keep slides  (skipped: $n_qc not in QC list, $n_unread unreadable)"
