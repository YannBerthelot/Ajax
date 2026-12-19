#!/usr/bin/env bash
# Bisect a red slow-tier run (.github/workflows/slow.yml), when cheap:
#   slow_bisect.sh LAST_GREEN NODE [NODE ...]
# The failing tests are re-run at the head first: passing there, they are
# flaky and the bisect stops. Otherwise git bisect walks the first-parent
# commits (the merges) since the last green run; a commit where a test does
# not exist yet is skipped. Writes result=flaky, result=<first bad sha>, or
# result=failed when the bisect could not name one.
set -euo pipefail
good=$1
shift
# A file outside the checkout, not a function: git runs it through sh, which
# drops bash's exported functions, and each step checks out another tree.
check=$(mktemp)
trap 'rm -f "$check"' EXIT
cat > "$check" <<'CHECK'
#!/usr/bin/env bash
uv sync --locked -q || exit 125
uv run pytest -q -p no:cacheprovider "$@"
case $? in
  0) exit 0 ;;
  # 4: a named test does not exist at this commit; 5: none collected.
  4 | 5) exit 125 ;;
  *) exit 1 ;;
esac
CHECK
if bash "$check" "$@"; then
  echo "result=flaky" >> "$GITHUB_OUTPUT"
  exit 0
fi
git bisect start --first-parent HEAD "$good"
if git bisect run bash "$check" "$@"; then
  echo "result=$(git rev-parse refs/bisect/bad)" >> "$GITHUB_OUTPUT"
else
  echo "result=failed" >> "$GITHUB_OUTPUT"
fi
git bisect reset
