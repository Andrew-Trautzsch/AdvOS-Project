#!/usr/bin/env bash
# initCheck.sh — AOS Fall 2026 weeks 0-3 readiness check (read-only).
# Verifies the M0 baseline and M1/M2/M3 prerequisites. Changes nothing, takes no lock.
# Usage: bash initCheck.sh [-g N] | tee output.txt      (N = group number)

set -u
GROUP="${AOS_GROUP:-}"
while getopts "g:" o; do case "$o" in g) GROUP="$OPTARG";; esac; done

have()    { command -v "$1" >/dev/null 2>&1; }
section() { printf '\n===== %s =====\n' "$1"; }
kv()      { printf '  %-22s %s\n' "$1:" "$2"; }
try()     { if have "$1"; then printf '\n$ %s\n' "$*"; "$@" 2>&1 | sed 's/^/  /'
            else printf '\n$ %s  (not found)\n' "$*"; fi; }

printf 'AOS weeks 0-3 readiness check\n'
printf 'time: %s   group: %s\n' "$(date -Is 2>/dev/null || date)" "${GROUP:-<unset>}"

section "1. Host & OS"
kv host "$(hostname -f 2>/dev/null || hostname)"
kv user "$(id -un) (uid=$(id -u))"
try uname -r
[ -r /etc/os-release ] && kv os "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")"

section "2. GPU & driver"
if have nvidia-smi; then
  try nvidia-smi --query-gpu=index,name,driver_version,compute_mode,mig.mode.current,memory.total --format=csv
  kv cuda "$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
else
  kv nvidia-smi "not found (are you on the GPU node?)"
fi

section "3. cgroup v2 (M1 caps)"
kv unified "$(stat -fc %T /sys/fs/cgroup 2>/dev/null)  (want cgroup2fs)"
u="/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers"
[ -r "$u" ] && kv delegated "$(cat "$u")  (want cpu memory pids)" || kv delegated "none found"

section "4. Podman + Quadlet"
try podman --version
have podman && try podman info --format 'rootless={{.Host.Security.Rootless}} storage={{.Store.GraphDriverName}} runtime={{.Host.OCIRuntime.Name}}'
q="/usr/libexec/podman/quadlet"
[ -x "$q" ] && kv quadlet "$q" || kv quadlet "not found (ships with podman)"

section "5. CDI GPU (nvidia.com/gpu)"
try nvidia-ctk cdi list
if ls /etc/cdi /var/run/cdi >/dev/null 2>&1; then
  kv cdi-spec "$(grep -rl nvidia.com/gpu /etc/cdi /var/run/cdi 2>/dev/null | head -1 || echo 'none naming nvidia.com/gpu')"
else
  kv cdi-spec "no /etc/cdi or /var/run/cdi"
fi

section "6. Storage"
kv "/models" "$([ -d /models ] && { [ -w /models ] && echo 'present, WRITABLE (want read-only)' || echo 'present, read-only'; } || echo 'not mounted')"
if [ -n "$GROUP" ]; then
  s="/scratch/aos/g${GROUP}"
  kv "$s" "$([ -d "$s" ] && { [ -w "$s" ] && echo writable || echo 'present, not writable'; } || echo 'not present')"
fi

section "7. Port block"
if [ -n "$GROUP" ]; then
  lo=$((30000+GROUP*1000)); hi=$((lo+999))
  if have ss; then
    n=$(ss -ltnH 2>/dev/null | awk -v lo=$lo -v hi=$hi '{k=split($4,a,":");p=a[k]+0} p>=lo&&p<=hi{c++} END{print c+0}')
    kv "block $lo-$hi" "$([ "$n" -eq 0 ] && echo free || echo "$n listener(s) in use")"
  else
    kv ports "ss not found"
  fi
else
  kv ports "pass -g N to check block 3N000-3N999"
fi

section "8. Git & Python (M3)"
try git --version
kv git-user "$(git config --global user.name 2>/dev/null || echo '<unset>')"
try python3 --version
