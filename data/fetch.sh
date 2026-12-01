#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

revision=b535dabf44e8993ae75d45bcdeb8dc761eae87c2
repository=https://github.com/richtertill/OrthoReg.git
target=upstream/OrthoReg

verify_checkout() {
    local checkout=$1
    [[ -d "$checkout/.git" ]] &&
        [[ "$(git -C "$checkout" rev-parse HEAD)" == "$revision" ]] &&
        [[ -z "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]]
}

if [[ -e "$target" ]]; then
    if ! verify_checkout "$target"; then
        echo "Expected a clean OrthoReg checkout at $revision in $target" >&2
        exit 1
    fi
else
    mkdir -p upstream
    staging=$(mktemp -d upstream/.orthoreg.XXXXXX)
    trap 'rm -rf -- "$staging"' EXIT
    git init -q "$staging"
    git -C "$staging" fetch --depth 1 "$repository" "$revision"
    git -C "$staging" checkout -q --detach FETCH_HEAD
    if ! verify_checkout "$staging"; then
        echo "Fetched OrthoReg checkout failed verification" >&2
        exit 1
    fi
    mv -T -- "$staging" "$target"
fi
printf 'OrthoReg %s\n' "$revision"
