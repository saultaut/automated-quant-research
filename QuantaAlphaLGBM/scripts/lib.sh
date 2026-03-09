#!/bin/bash
# Shared utilities for QuantaAlphaLGBM scripts

# Use PYTHON env var if set, otherwise default to cct conda env, then python3
if [ -z "${PYTHON:-}" ]; then
    if [ -x "/opt/anaconda3/envs/cct/bin/python" ]; then
        PYTHON="/opt/anaconda3/envs/cct/bin/python"
    else
        PYTHON="python3"
    fi
fi
export PYTHON

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2
}

ensure_dir() {
    mkdir -p "$1"
}

json_get() {
    # Usage: json_get <file> <key>
    $PYTHON -c "import json; print(json.load(open('$1'))['$2'])"
}

substitute_vars() {
    # Usage: substitute_vars <template_file> VAR1=val1 VAR2=val2 ...
    # Outputs substituted content to stdout
    local template_file="$1"
    shift

    local content
    content=$(cat "$template_file")

    for pair in "$@"; do
        local var="${pair%%=*}"
        local val="${pair#*=}"
        content="${content//\{$var\}/$val}"
    done

    echo "$content"
}

claude_prompt() {
    # Usage: claude_prompt <prompt_text> <system_file> [extra_args...]
    # Calls claude -p with tools enabled
    local prompt_text="$1"
    local system_file="$2"
    shift 2

    local system_text=""
    if [ -n "$system_file" ] && [ -f "$system_file" ]; then
        system_text=$(cat "$system_file")
    fi

    local cmd=(
        claude -p "$prompt_text"
        --allowedTools "Bash" "Write" "Read" "Edit"
        --model "$CLAUDE_MODEL"
        --dangerously-skip-permissions
        --print
        --no-session-persistence
    )

    if [ -n "$system_text" ]; then
        cmd+=(--system-prompt "$system_text")
    fi

    # Add any extra args
    cmd+=("$@")

    log "Calling claude -p (model=$CLAUDE_MODEL)..."
    env -u CLAUDECODE "${cmd[@]}"
    local exit_code=$?

    if [ $exit_code -ne 0 ]; then
        log "ERROR: claude -p exited with code $exit_code"
        return $exit_code
    fi
}
