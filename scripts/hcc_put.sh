#!/bin/bash
# Copy a local file to the hcc node with scp, and verify it arrived intact.
#
#   scripts/hcc_put.sh scripts/data_value_experiment.py gga/scripts/data_value_experiment.py
#
# Why this exists. hcc.sh carries its payload on the ssh command line, so everything it sends
# is capped by ARG_MAX, and the payload is base64'd twice on the way (once by the caller, once
# by hcc.sh) -- a 100KB script becomes ~180KB of command line and the connection hangs until
# the timeout. Three earlier attempts at that cap all failed in ways worth recording, because
# each looked like it had worked:
#
#   * fetching scripts with curl inside the container, where curl does not exist. The chain
#     had no error check, so it ran a stale script and printed SWEEP COMPLETE.
#   * inlining a heredoc, where `base64 -i` (a BSD flag this shell's base64 does not have)
#     produced an empty heredoc and truncated the remote file to zero bytes. An empty file
#     passes both `python3 -c ast.parse` and `bash -n`, so neither syntax gate noticed, and
#     the sweep again reported completion having run nothing.
#   * chunking the base64 over several hcc.sh calls, which worked for the first chunk and then
#     hung for 10 minutes per attempt on the second.
#
# scp has no such cap and needs one connection. The password still comes from the Keychain and
# is never written to disk, argv, or the log. The transfer lands on a staging path and is only
# renamed after its md5 matches, so a failed copy leaves the existing remote file alone rather
# than replacing a working script with a damaged one.
set -u

SRC="${1:?usage: hcc_put.sh <local-path> <remote-path-under-/local/home/nikeghbal>}"
DEST="${2:?usage: hcc_put.sh <local-path> <remote-path-under-/local/home/nikeghbal>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REMOTE_ROOT="${HCC_REMOTE_ROOT:-/local/home/nikeghbal}"
ATTEMPTS="${HCC_ATTEMPTS:-3}"
PAUSE="${HCC_PAUSE:-20}"

[ -f "$SRC" ] || { echo "hcc_put.sh: no such file: $SRC" >&2; exit 1; }
size=$(wc -c < "$SRC" | tr -d ' ')
[ "$size" -gt 0 ] || { echo "hcc_put.sh: $SRC is empty; refusing to send" >&2; exit 1; }
sum=$(md5 -q "$SRC" 2>/dev/null || md5sum "$SRC" | cut -d' ' -f1)

staging="$REMOTE_ROOT/$DEST.incoming"
HCC_PW="$(security find-generic-password -a nikeghbal -s cmvm54-ssh -w)" || {
  echo "hcc_put.sh: no password in Keychain (service cmvm54-ssh, account nikeghbal)" >&2
  exit 1
}
export HCC_PW HCC_SRC="$SRC" HCC_TARGET="hcc:$staging"

driver=$(mktemp -t hccput.XXXXXX.exp)
trap 'rm -f "$driver"' EXIT
cat > "$driver" <<'EXPECT'
set timeout 180
set pw $env(HCC_PW)
# -O forces the old scp protocol: the node's sftp subsystem is not reliably enabled, and the
# newer sftp-backed scp fails on it with a bare "subsystem request failed".
spawn scp -O -o ConnectTimeout=40 -o ControlMaster=no -o LogLevel=ERROR \
          $env(HCC_SRC) $env(HCC_TARGET)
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

echo "hcc_put.sh: $SRC -> $DEST  ($size bytes, md5 $sum)"
sent=0
for attempt in $(seq 1 "$ATTEMPTS"); do
  if expect -f "$driver" 2>&1 | grep -v -i "assword" | grep -v "^$"; then :; fi
  # scp's own exit status is lost through the pipe above, so the checksum below is what
  # decides whether this worked -- which is the check that actually matters anyway.
  verdict=$({
    echo "if [ ! -f $staging ]; then echo ABSENT; exit 0; fi"
    echo "got=\$(md5sum $staging | cut -d' ' -f1)"
    echo "bytes=\$(wc -c < $staging)"
    echo "if [ \"\$got\" = \"$sum\" ] && [ \"\$bytes\" = \"$size\" ]; then"
    echo "  mkdir -p \$(dirname $REMOTE_ROOT/$DEST)"
    echo "  mv $staging $REMOTE_ROOT/$DEST && echo \"OK \$bytes \$got\""
    echo "else"
    echo "  echo \"MISMATCH sent $sum/$size got \$got/\$bytes\"; rm -f $staging"
    echo "fi"
  } | "$HERE/hcc.sh" 2>&1 | grep -E '^(OK|MISMATCH|ABSENT)' | tail -1)
  case "$verdict" in
    OK*) echo "hcc_put.sh: $verdict"; sent=1; break ;;
    *)   echo "hcc_put.sh: attempt $attempt did not land (${verdict:-no response})" >&2 ;;
  esac
  [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$PAUSE"
done

[ "$sent" = 1 ] || { echo "hcc_put.sh: failed after $ATTEMPTS attempts" >&2; exit 1; }
