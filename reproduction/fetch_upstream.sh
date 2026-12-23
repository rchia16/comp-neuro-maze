#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/reproduction/upstream"
mkdir -p "$DEST" "$ROOT/results/reproduction"
fetch() {
  local repo="$1" path="$2" sha="$3"
  if [[ ! -d "$path/.git" ]]; then
    git clone "$repo" "$path"
  fi
  if [[ "$(git -C "$path" remote get-url origin)" != "$repo" ]]; then
    echo "Unexpected origin at $path; inspect manually" >&2; return 1
  fi
  if [[ -n "$(git -C "$path" status --porcelain)" ]]; then
    echo "Uncommitted changes at $path; not modifying" >&2; return 1
  fi
  if ! git -C "$path" cat-file -e "$sha^{commit}" 2>/dev/null; then git -C "$path" fetch origin "$sha"; fi
  git -C "$path" checkout --detach "$sha"
  git -C "$path" rev-parse HEAD
}
case "${1:-all}" in
  pybrid) fetch https://github.com/alec-tschantz/pybrid.git "$DEST/pybrid" e767129814afcef3499379b670eb0afd6f415717 | tee "$ROOT/results/reproduction/pybrid_commit.txt" ;;
  zhang) fetch https://github.com/ryzhang1/Inductive_bias.git "$DEST/Inductive_bias" 7bf213ce0c2dc7b98e06cd78cb370fc7c226c971 | tee "$ROOT/results/reproduction/zhang_commit.txt" ;;
  all) "$0" pybrid; "$0" zhang ;;
  *) echo "Usage: $0 [all|pybrid|zhang]" >&2; exit 2 ;;
esac
