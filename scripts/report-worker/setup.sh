#!/usr/bin/env bash
# Run interactively in WSL from the source checkout. Never accepts a token argument.
set -euo pipefail
set +x
cd "$(dirname "$0")"
export WRANGLER_SEND_METRICS=false
cf() { npx --yes wrangler@4.177.0 "$@"; }

node --test worker.test.mjs
if ! cf whoami --json >/dev/null; then
    read -r -p 'Press Enter when ready to authorize Cloudflare in your browser. '
    cf login --device --browser=false --scopes account:read user:read workers_scripts:write
fi
cf whoami --json >/dev/null

output=$(mktemp)
trap 'rm -f "$output"' EXIT
cf deploy --strict | tee "$output"
origin=$(grep -Eo 'https://kitshot-report\.[a-z0-9-]+\.workers\.dev' "$output" | tail -1)
test -n "$origin"
echo 'Create a fine-grained GitHub token for junepaykim/kitshot-reports ONLY.'
echo 'Select Only select repositories > kitshot-reports. Check Issues: Read and write.'
echo 'https://github.com/settings/personal-access-tokens/new?name=Kitshot+Reports&target_name=junepaykim&issues=write'
read -r -s -p 'Paste the token here (hidden), then press Enter: ' token
echo
if [[ ! "$token" =~ ^github_pat_[A-Za-z0-9_]+$ ]]; then
    echo 'Expected a fine-grained GitHub token.' >&2
    exit 1
fi
# Confirm the new token can see the private inbox before installing it.
printf '%s' "$token" | python3 -c '
import http.client, json, sys
conn = http.client.HTTPSConnection("api.github.com", timeout=15)
conn.request("GET", "/repos/junepaykim/kitshot-reports", headers={
    "Authorization": "Bearer " + sys.stdin.read(), "User-Agent": "Kitshot-Reports"
})
response = conn.getresponse()
if response.status != 200:
    raise SystemExit("Check the token and selected repository.")
repo = json.load(response)
if not (repo.get("private") and repo.get("has_issues") and repo.get("full_name") == "junepaykim/kitshot-reports"):
    raise SystemExit("The private inbox is unavailable.")
'
printf '%s' "$token" | cf secret put GITHUB_TOKEN
unset token

# Invalid JSON fields exercise the deployed validation path without opening a real issue.
for i in {1..12}; do
    status=$(curl --max-time 8 -s -o /dev/null -w '%{http_code}' \
        -H 'Content-Type: application/json' --data '{}' "$origin/reports") || status=000
    if [[ "$status" == 400 ]]; then
        python3 - "$origin/reports" <<'PY'
from pathlib import Path
import re
import sys
config = Path("../../config/default.toml")
updated, count = re.subn(r'(?m)^report_url = "[^"]*"$', f'report_url = "{sys.argv[1]}"', config.read_text())
if count != 1:
    raise SystemExit("Check ui.report_url in config/default.toml.")
config.write_text(updated)
PY
        echo "Configured $origin/reports. Verify receipt using synthetic data before release."
        exit 0
    fi
    sleep 3
done
echo 'Could not verify the relay. The app configuration was left unchanged.' >&2
exit 1
