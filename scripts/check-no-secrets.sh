#!/usr/bin/env bash
# Fails when the git index holds a .env file or any value from the local .env.
# Prints file names only, never the matched text.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
common=$(git rev-parse --path-format=absolute --git-common-dir)
env_file=${POLLOI_ENV_FILE:-$(dirname "$common")/.env}
status=0

env_paths=$(git -C "$root" ls-files --cached | grep -E '(^|/)\.env($|\.)' | grep -v -E '(^|/)\.env\.example$' || true)
if [ -n "$env_paths" ]; then
	echo "secret check: .env file in the index:" >&2
	echo "$env_paths" >&2
	status=1
fi

if [ -f "$env_file" ]; then
	values=$(mktemp)
	trap 'rm -f "$values"' EXIT
	sed -n -E 's/^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=//p' "$env_file" |
		sed -E "s/^[\"']//; s/[\"'][[:space:]]*$//; s/[[:space:]]+$//" |
		awk 'length($0) >= 8' >"$values"
	if [ -s "$values" ]; then
		leaks=$(git -C "$root" grep --cached -l -F -f "$values" || true)
		if [ -n "$leaks" ]; then
			echo "secret check: a value from $env_file appears in:" >&2
			echo "$leaks" >&2
			status=1
		fi
	fi
fi

exit "$status"
