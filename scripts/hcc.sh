#!/bin/bash
# Run a command on the TUM hcc node. Reads the script from stdin, prints its output.
#
#   echo 'nvidia-smi -L' | scripts/hcc.sh
#   scripts/hcc.sh < some_script.sh
#
# Two problems this solves, both from CONNECT.md section 4. Quoting and non-ASCII break when
# inlined into an expect `spawn` line, so the command is base64-encoded and decoded remotely
# -- the spawn line then carries exactly one argument with no shell metacharacters. And the
# jump through cmvm54 fails transiently ("banner exchange timed out") often enough that a
# single attempt is unreliable, so this retries with a pause between tries rather than
# reporting a working node as down. The pause matters: TUM throttles rapid repeat attempts,
# so retrying in a tight loop makes it worse, not better.
#
# The password is read from the Keychain into the environment for the life of one expect
# process and never written to disk, argv, or the log.
set -u

ATTEMPTS="${HCC_ATTEMPTS:-4}"
PAUSE="${HCC_PAUSE:-20}"
TIMEOUT="${HCC_TIMEOUT:-600}"

payload=$(base64 < /dev/stdin | tr -d '\n')
HCC_PW="$(security find-generic-password -a nikeghbal -s cmvm54-ssh -w)" || {
  echo "hcc.sh: no password in Keychain (service cmvm54-ssh, account nikeghbal)" >&2
  exit 1
}
export HCC_PW
export HCC_PAYLOAD="$payload"
export HCC_TIMEOUT="$TIMEOUT"

driver=$(mktemp -t hcc.XXXXXX.exp)
trap 'rm -f "$driver"' EXIT
cat > "$driver" <<'EXPECT'
set timeout $env(HCC_TIMEOUT)
set pw $env(HCC_PW)
set payload $env(HCC_PAYLOAD)
# Output stays visible: ssh never echoes the password itself, only its prompt, and the
# caller filters that line out. Disabling the log would also discard the command's output.
spawn ssh -o ConnectTimeout=40 -o ControlMaster=no -o ServerAliveInterval=15 \
          -o ServerAliveCountMax=6 -o LogLevel=ERROR hcc \
          "echo $payload | base64 --decode | bash -s"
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

for attempt in $(seq 1 "$ATTEMPTS"); do
  output=$(expect -f "$driver" 2>&1)
  status=$?
  # Strip the one line the remote nologin shell on the jump host always emits, and any
  # echoed password prompt, so callers get clean output.
  cleaned=$(printf '%s\n' "$output" \
            | grep -v -i "assword" \
            | grep -v "This account is currently not available." \
            | grep -v "banner exchange" \
            | grep -v "Connection to UNKNOWN port")
  if [ "$status" -eq 0 ] && [ -n "${cleaned//[[:space:]]/}" ]; then
    printf '%s\n' "$cleaned"
    exit 0
  fi
  if [ "$attempt" -lt "$ATTEMPTS" ]; then
    echo "hcc.sh: attempt $attempt failed (status $status), waiting ${PAUSE}s" >&2
    sleep "$PAUSE"
  fi
done

echo "hcc.sh: all $ATTEMPTS attempts failed" >&2
printf '%s\n' "${cleaned:-}" >&2
exit 1
