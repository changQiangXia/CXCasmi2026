#!/usr/bin/env bash
# Download the suffix of a large file with resumable parallel HTTP ranges.
set -u

URL_FILE="$1"
OUT_DIR="$2"
START_BYTES="$3"
TOTAL_BYTES="$4"
PARTS="${5:-64}"
CONC="${6:-48}"

mkdir -p "$OUT_DIR"
URL="$(head -n 1 "$URL_FILE")"

fetch_one() {
  local i="$1" s="$2" e="$3"
  local f="$OUT_DIR/part_$(printf '%03d' "$i").bin"
  local want=$(( e - s + 1 ))
  local have=0
  [ -f "$f" ] && have=$(stat -c%s "$f")
  if [ "$have" -gt "$want" ]; then
    echo "part $i overrun: $have > $want" >&2
    return 1
  fi
  local max_time="${CURL_MAX_TIME:-300}"
  while [ "$have" -lt "$want" ]; do
    curl -sS --fail --connect-timeout 20 --max-time "$max_time" \
      -r "$(( s + have ))-$e" -o - "$URL" >> "$f" || true
    local new
    new=$(stat -c%s "$f" 2>/dev/null || echo "$have")
    if [ "$new" -gt "$want" ]; then
      echo "part $i overrun: $new > $want" >&2
      return 1
    fi
    if [ "$new" -le "$have" ]; then
      sleep 5
    else
      have="$new"
    fi
  done
  echo "part $i done ($have bytes)"
}

export -f fetch_one
export URL OUT_DIR

: > "$OUT_DIR/todo.txt"
remaining=$(( TOTAL_BYTES - START_BYTES ))
for i in $(seq 0 $(( PARTS - 1 ))); do
  s=$(( START_BYTES + i * remaining / PARTS ))
  e=$(( START_BYTES + (i + 1) * remaining / PARTS - 1 ))
  f="$OUT_DIR/part_$(printf '%03d' "$i").bin"
  want=$(( e - s + 1 ))
  have=0
  [ -f "$f" ] && have=$(stat -c%s "$f")
  [ "$have" -ge "$want" ] && continue
  echo "$i $s $e" >> "$OUT_DIR/todo.txt"
done

echo "[dl] $(wc -l < "$OUT_DIR/todo.txt") suffix parts; start=$START_BYTES total=$TOTAL_BYTES concurrency=$CONC"
xargs -a "$OUT_DIR/todo.txt" -n3 -P "$CONC" bash -c 'fetch_one "$@"' _ || {
  echo "[dl] suffix ranges failed" >&2
  exit 1
}
echo "[dl] all suffix parts complete"

