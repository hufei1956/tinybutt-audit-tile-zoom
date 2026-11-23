#!/bin/bash
# Retry original-resolution downloads for images that only got the 640px version.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$S")"; PY=${PYTHON:-python}
RES="${BUTT_RESULTS_DIR:-$REPO/results}"
mkdir -p "$RES/tiles/logs" "$RES/pilot_logs"
D=${TACO_DATA_DIR:?set TACO_DATA_DIR}; F=$D/unofficial_failed.txt; OUT="$RES"
cp $F "$OUT/unofficial_failed_round3.txt"
grep "only 640px" $F | while IFS=$'\t' read fn url msg; do
  rc=1
  for k in 1 2 3; do curl -sSfL --max-time 900 -o "$D/$fn.orig" "$url" && rc=0 && break; sleep 10; done
  if [ $rc = 0 ]; then mv "$D/$fn.orig" "$D/$fn"; echo "orig ok $fn"; else rm -f "$D/$fn.orig"; echo "orig FAIL $fn $url"; fi
done
$PY "$S/31_check_unofficial.py"
echo RETRY_DONE
