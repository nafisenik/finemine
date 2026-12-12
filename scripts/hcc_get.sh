#!/bin/bash
# Copy a file from the hcc node to this machine with scp, and verify it arrived intact.
#
#   scripts/hcc_get.sh gga/dist/data_value/dump.json /tmp/dump.json
#
# The mirror image of hcc_put.sh, and it exists for the same reason that script does.
# hcc.sh carries its payload on the ssh command line, which caps what can be sent; what is
# less obvious is that it also caps what can be *received*. Piping a 131KB base64 of a
# results dump back through the expect wrapper returned an empty file three times, with no
# error -- the command succeeded on the node and the output never arrived. An empty file that
# looks like a successful transfer is the same failure mode that made two sweeps print
# SWEEP COMPLETE having trained nothing, so this script refuses to produce one: the remote
# md5 and size are read first, and the local copy is only moved into place once both match.
set -u

SRC="${1:?usage: hcc_get.sh <remote-path-under-/local/home/nikeghbal> <local-path>}"
DEST="${2:?usage: hcc_get.sh <remote-path-under-/local/home/nikeghbal> <local-path>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REMOTE_ROOT="${HCC_REMOTE_ROOT:-/local/home/nikeghbal}"
ATTEMPTS="${HCC_ATTEMPTS:-3}"
PAUSE="${HCC_PAUSE:-20}"

remote="$REMOTE_ROOT/$SRC"
# What we expect to receive, read from the node before transferring anything.
# tr -d '\r' matters: hcc.sh runs through an expect pty, so every line comes back with a
# trailing carriage return, and a size of "131825\r" fails `[ -gt 0 ]` with the value printed
# in the error as though it were a valid integer.
stat_line=$(printf '%s\n' \
  "if [ ! -f $remote ]; then echo ABSENT; else echo \"META \$(md5sum $remote | cut -d' ' -f1) \$(wc -c < $remote)\"; fi" \
  | "$HERE/hcc.sh" 2>&1 | tr -d '\r' | grep -E '^(META|ABSENT)' | tail -1)
case "$stat_line" in
  META*) sum=$(echo "$stat_line" | awk '{print $2}')
         size=$(echo "$stat_line" | awk '{print $3}') ;;
  *)     echo "hcc_get.sh: $remote not found on the node" >&2; exit 1 ;;
esac
[ "${size:-0}" -gt 0 ] || { echo "hcc_get.sh: $remote is empty" >&2; exit 1; }

HCC_PW="$(security find-generic-password -a nikeghbal -s cmvm54-ssh -w)" || {
  echo "hcc_get.sh: no password in Keychain (service cmvm54-ssh, account nikeghbal)" >&2
  exit 1
}
staging="$DEST.incoming"
export HCC_PW HCC_SOURCE="hcc:$remote" HCC_DEST="$staging"

driver=$(mktemp -t hccget.XXXXXX.exp)
trap 'rm -f "$driver" "$staging"' EXIT
cat > "$driver" <<'EXPECT'
set timeout 180
set pw $env(HCC_PW)
# -O forces the old scp protocol, as in hcc_put.sh: the node's sftp subsystem is not
# reliably enabled and the sftp-backed scp fails on it with a bare "subsystem request failed".
spawn scp -O -o ConnectTimeout=40 -o ControlMaster=no -o LogLevel=ERROR \
          $env(HCC_SOURCE) $env(HCC_DEST)
expect {
  -re "assword:" { send "$pw\r"; exp_continue }
  -re "Permission denied" { exit 11 }
  timeout { exit 12 }
  eof
}
set rc 0
catch { set rc [lindex [wait] 3] }
exit $rc
EXPECT

echo "hcc_get.sh: $SRC -> $DEST  (expecting $size bytes, md5 $sum)"
got=0
for attempt in $(seq 1 "$ATTEMPTS"); do
  rm -f "$staging"
  if expect -f "$driver" 2>&1 | grep -v -i "assword" | grep -v "^$"; then :; fi
  # scp's status is lost through that pipe, so the checksum is what decides.
  if [ -f "$staging" ]; then
    local_sum=$(md5 -q "$staging" 2>/dev/null || md5sum "$staging" | cut -d' ' -f1)
    local_size=$(wc -c < "$staging" | tr -d ' ')
    if [ "$local_sum" = "$sum" ] && [ "$local_size" = "$size" ]; then
      mv "$staging" "$DEST"
      echo "hcc_get.sh: OK $local_size $local_sum"
      got=1
      break
    fi
    echo "hcc_get.sh: attempt $attempt MISMATCH want $sum/$size got $local_sum/$local_size" >&2
  else
    echo "hcc_get.sh: attempt $attempt produced no file" >&2
  fi
  [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$PAUSE"
done

[ "$got" = 1 ] || { echo "hcc_get.sh: failed after $ATTEMPTS attempts" >&2; exit 1; }
