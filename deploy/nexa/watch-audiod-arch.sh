#!/usr/bin/env bash
set -eu

once=0
home_health=0
interval=
samples=
host=nexa
usage() {
    echo "Uso: $0 [--home-health] [--once | --samples cantidad] [--interval segundos] [--host alias-ssh]" >&2
    echo "Con --home-health, sin --samples se toma una sola muestra." >&2
    exit 2
}

while (($#)); do
    case $1 in
        --home-health) home_health=1 ;;
        --once) once=1 ;;
        --samples) shift; samples=${1:-}; [[ -n $samples ]] || usage ;;
        --interval) shift; interval=${1:-}; [[ -n $interval ]] || usage ;;
        --host) shift; host=${1:-} ;;
        *) usage ;;
    esac
    (($#)) || usage
    shift
done
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9.@_-]*$ ]] || usage
[[ -z $interval || $interval =~ ^[1-9][0-9]*$ ]] || usage
script=$(cd "$(dirname "$0")" && pwd)/watch_audio.py

probe() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=30 "$host" \
        /opt/nexa/ml-venv/bin/python -IB - "$@" < "$script"
}

if ((home_health)) || [[ -n $samples ]]; then
    [[ -z $samples || $once == 0 ]] || usage
    samples=${samples:-1}
    interval=${interval:-10}
    [[ $samples =~ ^[1-9][0-9]{0,3}$ && $interval =~ ^[1-9][0-9]{0,3}$ ]] || usage
    ((samples <= 8641 && interval <= 3600)) || usage
    if ((home_health)); then
        probe home-health "$samples" "$interval"
    else
        probe "$samples" "$interval"
    fi
    exit 0
fi

interval=${interval:-5}
while :; do
    if [[ -t 1 && $once == 0 ]]; then printf '\033[H\033[2J'; fi
    rc=0
    probe human || rc=$?
    if ((once)); then exit "$rc"; fi
    sleep "$interval"
done
