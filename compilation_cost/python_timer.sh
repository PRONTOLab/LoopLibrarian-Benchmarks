#!/bin/bash
# PYTHON for polygeist_build.sh during Table 8 builds: runs the real Python
# ($LL_TIMED_PYTHON) and appends start, end, exit code and arguments of each
# call to $LL_TIMED_PYTHON_LOG, so the build time can be split by stage.
s=$(date +%s.%N)
"$LL_TIMED_PYTHON" "$@"
rc=$?
e=$(date +%s.%N)
printf '%s\t%s\t%s\t%s\n' "$s" "$e" "$rc" "$(printf '%s ' "$@" | tr '\n\t' '  ')" >> "${LL_TIMED_PYTHON_LOG:-/dev/null}"
exit $rc
