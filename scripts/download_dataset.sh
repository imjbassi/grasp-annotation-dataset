#!/usr/bin/env bash
#
# download_dataset.sh — fetch a free, publicly available robot-arm manipulation
# dataset into data/raw/, and verify its integrity.
#
# Default source: BridgeData V2 (UC Berkeley RAIL Lab) — 60k+ teleoperated
# manipulation trajectories (pick, place, push, grasp) recorded from real WidowX
# robot arms. It is released for free research use and is distributed as plain
# RGB image sequences + mp4, so no robot, GPU, or simulator is needed.
#   Project page: https://rail.eecs.berkeley.edu/datasets/bridge_release/
#
# Alternative source: Open X-Embodiment "jaco_play" (Kinova Jaco arm doing
# tabletop pick-and-place), hosted on a public Google Cloud bucket. Enable it
# with:  ./download_dataset.sh jaco
#
# Both are large. The bridge source is the full raw teleoperation archive
# (about 411 GB); the jaco source is a single 58 MB train shard (of 128) plus
# its metadata. Pass a second arg to change the destination.
#
# Integrity:
#   * scripts/checksums.sha256 holds known SHA-256 digests (the two jaco
#     metadata files; add the BridgeData zip after a trusted download).
#   * scripts/checksums.md5 holds MD5 digests recovered from the public GCS
#     object metadata for the jaco files (the tfrecord is only available that
#     way, so its pin is MD5, not SHA-256).
#   * BridgeData has no upstream SHA-256 published at the time of writing. Set
#     BRIDGE_SHA256=<hex> or pin the digest in scripts/checksums.sha256; if no
#     digest is pinned, the script prints the computed SHA-256 so you can pin it.
#   * A mismatch aborts before anything is extracted.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKSUM_DIR="${CHECKSUM_DIR:-$SCRIPT_DIR}"

sha256_of() {
  local file="$1" out=""
  if command -v sha256sum >/dev/null 2>&1; then
    out="$(sha256sum "$file" 2>/dev/null | awk '{print $1}' || true)"
  fi
  if [ -z "$out" ] && command -v shasum >/dev/null 2>&1; then
    out="$(shasum -a 256 "$file" 2>/dev/null | awk '{print $1}' || true)"
  fi
  [ -n "$out" ] || return 1
  printf '%s\n' "$out"
}

md5_of() {
  local file="$1" out=""
  if command -v md5sum >/dev/null 2>&1; then
    out="$(md5sum "$file" 2>/dev/null | awk '{print $1}' || true)"
  fi
  if [ -z "$out" ] && command -v shasum >/dev/null 2>&1; then
    out="$(shasum -a 1 "$file" 2>/dev/null | awk '{print $1}' || true)"
  fi
  [ -n "$out" ] || return 1
  printf '%s\n' "$out"
}

lookup_digest() {
  local name="$1" file="$2"
  [ -f "$file" ] || return 0
  awk -v f="$name" '$2 == f { print $1; exit }' "$file"
}

# verify_file <path> <digest-name> [override-sha256]
# Uses override-sha256 if given, else a SHA-256 pin, else an MD5 pin.
# With no pin it prints the computed SHA-256 and returns success.
verify_file() {
  local path="$1" name="$2" override="${3:-}"
  local expected="" algo=""
  if [ -n "$override" ]; then
    expected="$override"; algo="sha256"
  else
    expected="$(lookup_digest "$name" "$CHECKSUM_DIR/checksums.sha256")"
    if [ -n "$expected" ]; then
      algo="sha256"
    else
      expected="$(lookup_digest "$name" "$CHECKSUM_DIR/checksums.md5")"
      [ -n "$expected" ] && algo="md5"
    fi
  fi

  if [ -z "$expected" ]; then
    local computed=""
    computed="$(sha256_of "$path" || true)"
    echo "[integrity] no pinned digest for $name; computed SHA-256: ${computed:-<unavailable>}" >&2
    echo "[integrity] pin it in scripts/checksums.sha256 (or set BRIDGE_SHA256 for the bridge archive)." >&2
    return 0
  fi

  local actual=""
  if [ "$algo" = "sha256" ]; then
    actual="$(sha256_of "$path" || true)"
  else
    actual="$(md5_of "$path" || true)"
  fi
  if [ -z "$actual" ]; then
    echo "[warn] no $algo tool found; skipping integrity check for $name" >&2
    return 0
  fi
  if [ "$actual" != "$expected" ]; then
    echo "[integrity] FAILED: $algo mismatch for $name" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    return 1
  fi
  echo "[integrity] $algo OK for $name"
}

main() {
  local SOURCE="${1:-bridge}"
  local DEST="${2:-data/raw}"
  mkdir -p "$DEST"

  case "$SOURCE" in
    bridge)
      # The full raw teleoperation archive (about 411 GB of image sequences).
      # See the project page for the full list of archives.
      local URL="https://rail.eecs.berkeley.edu/datasets/bridge_release/data/demos_8_17.zip"
      echo "[download] BridgeData V2 -> $DEST"
      echo "[download] WARNING: this archive is about 411 GB. Press Ctrl-C to cancel." >&2
      echo "[download] $URL"
      curl -fL --retry 3 --proto '=https' --tlsv1.2 -o "$DEST/bridge_sample.zip" "$URL"
      verify_file "$DEST/bridge_sample.zip" "demos_8_17.zip" "${BRIDGE_SHA256:-}"
      echo "[download] unzipping ..."
      unzip -q -o "$DEST/bridge_sample.zip" -d "$DEST/bridge"
      echo "[download] done. Raw frames under $DEST/bridge"
      ;;

    jaco)
      # Requires gsutil (part of the Google Cloud SDK). Public, no auth needed.
      if ! command -v gsutil >/dev/null 2>&1; then
        echo "gsutil not found. Install the Google Cloud SDK:" >&2
        echo "  https://cloud.google.com/sdk/docs/install" >&2
        exit 1
      fi
      # These are the actual object names in the public bucket: the train split
      # has 128 shards, so the shard suffix is -of-00128 (not -of-00001).
      local JACO_BASE="gs://gresearch/robotics/jaco_play/0.1.0"
      local JACO_SHARD="jaco_play-train.tfrecord-00000-of-00128"
      echo "[download] Open X-Embodiment jaco_play (first train shard, 58 MB) -> $DEST/jaco_play"
      mkdir -p "$DEST/jaco_play"
      gsutil -m cp \
        "$JACO_BASE/$JACO_SHARD" \
        "$JACO_BASE/dataset_info.json" \
        "$JACO_BASE/features.json" \
        "$DEST/jaco_play/"
      verify_file "$DEST/jaco_play/$JACO_SHARD" "$JACO_SHARD"
      verify_file "$DEST/jaco_play/dataset_info.json" "dataset_info.json"
      verify_file "$DEST/jaco_play/features.json" "features.json"
      echo "[download] done. RLDS shards under $DEST/jaco_play"
      echo "[note] jaco_play is in RLDS/TFRecord format; extract_frames.py does NOT"
      echo "       read TFRecord/RLDS. Convert the shard to video or an image"
      echo "       sequence first, or use BridgeData V2 / the synthetic demo clip."
      ;;

    *)
      echo "Unknown source '$SOURCE'. Use 'bridge' or 'jaco'." >&2
      exit 1
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
