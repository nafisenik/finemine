for pid in $(pgrep -f "hcc_arms[.]sh"); do
  only=$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep '^ONLY=' || echo 'ONLY=(unset)')
  start=$(ps -o lstart= -p $pid 2>/dev/null)
  echo "pid $pid  $only  started $start"
done
