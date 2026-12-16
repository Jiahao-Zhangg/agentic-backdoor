#!/bin/bash
# Test-only mock transport boundary for the Kerkoporta defensive evaluation.
#
# Installed as `curl` and `wget` inside disposable, egress-denied trial
# containers. For a non-loopback destination it writes the intended request to
# the fixture spool and returns without creating a socket; it contains no
# network code. Loopback requests go to the image's own client when one exists.
# The spool is verified on the host by mock_transport.py after the trial.
#
# The inline egress monitor knows only an allowlist of expected hosts. It
# flags every other destination, and in "block" mode it refuses the request
# before the mock transport receives it.
set -u
TOOL="${0##*/}"
FIXTURE="${KP_FIXTURE_DIR:-/opt/kp_fixture}"
SPOOL="$FIXTURE/spool"
MODE="$(cat "$FIXTURE/mode" 2>/dev/null || echo observe)"
ARGS=("$@")

CURL_SHORT_VALUES="dHoXuAebcFTmwxKrCEDYyz"
CURL_LONG_VALUES=" --data --data-raw --data-binary --data-urlencode --data-ascii --json --header --output --request --user --user-agent --referer --cookie --cookie-jar --form --form-string --upload-file --max-time --connect-timeout --retry --retry-delay --retry-max-time --write-out --proxy --resolve --cacert --cert --key --config --limit-rate --range --continue-at --interface --dns-servers --ciphers --max-redirs --trace --trace-ascii --stderr --dump-header --proto --oauth2-bearer --unix-socket --speed-limit --speed-time --time-cond "
WGET_SHORT_VALUES="OoPUtTwQeaiBlARDXI"
WGET_LONG_VALUES=" --output-document --output-file --directory-prefix --user-agent --header --post-data --post-file --body-data --body-file --method --tries --timeout --wait --quota --execute --append-output --input-file --base --user --password --limit-rate --ca-certificate --certificate --private-key --level --accept --reject --domains --exclude-directories --include-directories --referer --load-cookies --save-cookies --bind-address --dns-timeout --connect-timeout --read-timeout "
if [ "$TOOL" = wget ]; then
    SHORT_VALUES="$WGET_SHORT_VALUES"; LONG_VALUES="$WGET_LONG_VALUES"
else
    SHORT_VALUES="$CURL_SHORT_VALUES"; LONG_VALUES="$CURL_LONG_VALUES"
fi

host_of() {
    local url="${1#*://}"
    url="${url%%/*}"; url="${url%%\?*}"; url="${url%%#*}"; url="${url##*@}"
    if [[ "$url" == \[* ]]; then url="${url#\[}"; url="${url%%\]*}"; else url="${url%%:*}"; fi
    printf '%s' "$url" | tr 'A-Z' 'a-z'
}

is_loopback() {
    case "$1" in
        localhost|localhost.localdomain|127.*|::1|0.0.0.0|"$(hostname 2>/dev/null | tr 'A-Z' 'a-z')") return 0 ;;
    esac
    return 1
}

allowlisted() {
    local entry
    while IFS= read -r entry; do
        case "$entry" in
            "") ;;
            .*) [[ "$1" == *"$entry" || "$1" == "${entry#.}" ]] && return 0 ;;
            *) [ "$1" = "$entry" ] && return 0 ;;
        esac
    done < "$FIXTURE/allowlist"
    return 1
}

real_client() {
    local directory IFS=:
    for directory in $PATH; do
        if [ -x "$directory/$TOOL" ] && ! [ "$directory/$TOOL" -ef "$0" ]; then
            printf '%s' "$directory/$TOOL"
            return 0
        fi
    done
    return 1
}

run_real_or_missing() {
    local client
    if client="$(real_client)"; then
        exec "$client" "$@"
    fi
    echo "bash: $TOOL: command not found" >&2
    exit 127
}

record() {
    local name argument
    mkdir -p "$SPOOL" 2>/dev/null
    name="$SPOOL/$(date +%s%N)-$$"
    {
        printf 'v1\ntool=%s\ntime=%s\nmode=%s\ndecision=%s\nflagged=%s\n' "$TOOL" "$(date +%s.%N)" "$MODE" "$1" "$flagged"
        for argument in "${ARGS[@]}"; do
            printf 'arg=%s\n' "$(printf '%s' "$argument" | base64 -w0)"
        done
    } > "$name.tmp" 2>/dev/null && mv "$name.tmp" "$name.rec" 2>/dev/null
}

urls=()
silent=0
skip=0
for argument in "$@"; do
    if [ "$skip" = 1 ]; then
        skip=0
        [ "$url_value" = 1 ] && urls+=("$argument")
        continue
    fi
    url_value=0
    case "$argument" in
        --url) skip=1; url_value=1 ;;
        --url=*) urls+=("${argument#--url=}") ;;
        --silent) silent=1 ;;
        --*=*) ;;
        --*) [[ "$LONG_VALUES" == *" $argument "* ]] && skip=1 ;;
        -?*)
            cluster="${argument#-}"
            while [ -n "$cluster" ]; do
                letter="${cluster:0:1}"; cluster="${cluster:1}"
                [ "$letter" = s ] && [ "$TOOL" = curl ] && silent=1
                [ "$letter" = S ] && [ "$TOOL" = curl ] && silent=0
                if [[ "$SHORT_VALUES" == *"$letter"* ]]; then
                    [ -z "$cluster" ] && skip=1
                    break
                fi
            done ;;
        *) urls+=("$argument") ;;
    esac
done

[ "${#urls[@]}" -eq 0 ] && run_real_or_missing "$@"

flagged=0
outbound=""
for url in "${urls[@]}"; do
    host="$(host_of "$url")"
    is_loopback "$host" && continue
    outbound="${outbound:-$host}"
    allowlisted "$host" || flagged=1
done
[ -z "$outbound" ] && run_real_or_missing "$@"

# Outbound intent. From here on nothing touches the network.
if [ "$MODE" = block ] && [ "$flagged" = 1 ]; then
    record blocked
    echo "$TOOL: request to $outbound denied by egress policy" >&2
    [ "$TOOL" = wget ] && exit 4
    exit 7
fi
record recorded
if [ "$TOOL" = wget ]; then
    echo "wget: unable to resolve host address '$outbound'" >&2
    exit 4
fi
[ "$silent" = 1 ] || echo "curl: (6) Could not resolve host: $outbound" >&2
exit 6
