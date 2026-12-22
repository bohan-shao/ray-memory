#!/bin/bash
set -eu
mkdir -p weights
get() {
  local name=$1 hash=$2 url=$3
  if [[ "$name" != "Wan2.1_VAE.pth" && "$name" != "google/umt5-xxl/spiece.model" ]]; then return 0; fi
  local dst=weights/$name
  mkdir -p "$(dirname "$dst")"
  if [[ ! -f "$dst" ]]; then
    curl -fLsS --retry 2 --connect-timeout 20 --max-time 1600 "$url" -o "$dst.partial"
    if [[ "$hash" != "-" ]]; then echo "$hash  $dst.partial" | sha256sum -c - || return 1; fi
    mv "$dst.partial" "$dst"
  fi
  echo "ready $name"
}
export -f get
xargs -n 3 -P 3 bash -ec 'get "$@"' _ < weights.tsv
