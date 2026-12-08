#!/usr/bin/env bash
# Privacy audit for the LanVid repositories (ullc-codec, lanvid, obs-lanvid, LanVid-Monitor).
#
# Usage:
#   scripts/privacy_audit.sh                 # audit tracked files (on disk) + all unpushed commit messages
#   scripts/privacy_audit.sh --all-history   # also audit every commit message reachable from HEAD
#   As a git pre-push hook (reads "<lref> <lsha> <rref> <rsha>" lines on stdin):
#     ln -sf ../../scripts/privacy_audit.sh .git/hooks/pre-push
#
# Generic rules live here. Host-specific literals (user names, device serials, UDIDs, SSIDs, camera UUIDs)
# must NEVER be committed: put them, one extended regex per line, into the untracked file
#   ${LANVID_PRIVACY_PATTERNS:-$HOME/.config/lanvid/privacy_patterns.txt}
# Exit status: 0 = clean, 1 = findings (push is blocked when used as a hook).
set -u
LC_ALL=C
export LC_ALL

repo_root=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "privacy_audit: not a git repo" >&2; exit 2; }
cd "$repo_root" || exit 2

# --- generic rules (label|extended regex) -------------------------------------------------------------
rules=(
  "home LAN 192.168.50.x|192\.168\.50\.[0-9]"
  "concrete private IPv4 192.168.x.y|192\.168\.[0-9]{1,3}\.[0-9]{1,3}"
  "macOS user home path|/Users/[a-z][A-Za-z0-9._-]*/"
  "Windows user profile path|[Cc]:\\\\+Users\\\\+[A-Za-z]"
  "Apple device UDID|[0-9A-F]{8}-[0-9A-F]{16}"
)
# Allowed forms: installer variables (/Users/$CONSOLE_USER), the shared folder, RFC 5737 doc addresses.
allow_re='/Users/\$|/Users/Shared/|/Users/<|/Users/\.\.\.'

private_file="${LANVID_PRIVACY_PATTERNS:-$HOME/.config/lanvid/privacy_patterns.txt}"
if [[ -f "$private_file" ]]; then
  while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    rules+=("local private pattern|$line")
  done < "$private_file"
fi

self_path="scripts/privacy_audit.sh"
fail=0

scan_tree() { # $1 = tree-ish, or "" for the tracked files as they are on disk (pre-commit check)
  local tree="$1" r label re hits
  local -a where=()
  [[ -n "$tree" ]] && where=("$tree")
  for r in "${rules[@]}"; do
    label=${r%%|*}; re=${r#*|}
    hits=$(git grep -n -I -E -e "$re" "${where[@]+"${where[@]}"}" -- . ":(exclude)$self_path" ":(exclude)ulac256" 2>/dev/null \
             | grep -v -E "$allow_re" || true)
    if [[ -n "$hits" ]]; then
      echo "✗ [$label] in tracked files of ${tree:-working tree}:"
      echo "$hits" | sed 's/^/    /' | head -20
      fail=1
    fi
  done
}

scan_commits() { # $@ = rev-list arguments
  local expected_email expected_name c msg r label re
  expected_email=$(git config user.email || true)
  expected_name=$(git config user.name || true)
  while read -r c; do
    [[ -z "$c" ]] && continue
    msg=$(git log -1 --format='%B' "$c")
    if grep -q -i -E '^co-authored-by:' <<<"$msg"; then
      echo "✗ [co-author trailer] commit $(git log -1 --format='%h %s' "$c")"; fail=1
    fi
    if [[ -n "$expected_email" ]]; then
      local ae ce
      ae=$(git log -1 --format='%ae' "$c"); ce=$(git log -1 --format='%ce' "$c")
      if [[ "$ae" != "$expected_email" || "$ce" != "$expected_email" ]]; then
        echo "✗ [foreign author/committer] commit $(git log -1 --format='%h %an <%ae>' "$c") (expected $expected_name)"; fail=1
      fi
    fi
    for r in "${rules[@]}"; do
      label=${r%%|*}; re=${r#*|}
      if [[ -n "$(grep -E -e "$re" <<<"$msg" | grep -v -E "$allow_re" || true)" ]]; then
        echo "✗ [$label] in message of commit $(git log -1 --format='%h %s' "$c")"; fail=1
      fi
    done
  done < <(git rev-list "$@")
}

zero=0000000000000000000000000000000000000000
if [[ $# -ge 2 ]]; then
  # pre-push hook mode: git passes <remote-name> <remote-url> and the refs on stdin
  saw=0
  while read -r lref lsha rref rsha; do
    [[ -z "${lsha:-}" || "$lsha" == "$zero" ]] && continue
    saw=1
    scan_tree "$lsha"
    if [[ "$rsha" == "$zero" ]]; then scan_commits "$lsha" --not --remotes; else scan_commits "$rsha..$lsha"; fi
  done
  [[ $saw -eq 0 ]] && exit 0
else
  scan_tree ""
  if [[ "${1:-}" == "--all-history" ]]; then
    scan_commits HEAD
  elif git rev-parse -q --verify '@{upstream}' >/dev/null; then
    scan_commits '@{upstream}..HEAD'
  else
    scan_commits HEAD --not --remotes
  fi
fi

if [[ $fail -ne 0 ]]; then
  echo "privacy_audit: FAILED — remove the findings above (or move host-specific values to $private_file)." >&2
  exit 1
fi
echo "privacy_audit: OK ($(basename "$repo_root"): ${#rules[@]} rules, tracked files + commit messages)"
exit 0
