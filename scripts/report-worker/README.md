# Kitshot report relay

Run `bash scripts/report-worker/setup.sh` from the WSL checkout with Node 24, npm,
Python 3 and curl. It tests the Worker, starts Cloudflare device login if needed,
deploys `kitshot-report` and prompts for a hidden GitHub token. For a new Cloudflare
account, choose a workers.dev subdomain when prompted.

Use a [fine-grained token](https://github.com/settings/personal-access-tokens/new?name=Kitshot+Reports&target_name=junepaykim&issues=write)
restricted to **Only select repositories** → **kitshot-reports**, with **Issues**
set to **Read and write**. Leave all other permissions at their defaults. Keep the
repository private with Issues enabled. The Worker uses `user-report` and one of
`setup`, `sync`, `render`, `plugin`, `ui` and `other` as labels.

The script checks access to the private repository and stores the token as a Worker
secret. It probes the deployment with an invalid payload before writing the HTTPS
address to `ui.report_url` in `config/default.toml`. A 400 probe verifies reachability
and validation. Confirm write permission separately with a synthetic report and
compare its receipt number to the issue. Never use real diagnostics for smoke tests.

From this directory, use `node --test worker.test.mjs` for offline checks.
To rotate the token, run `npx wrangler@4.177.0 secret put GITHUB_TOKEN` interactively.
Set `ACCEPTING_REPORTS` to `"false"` in wrangler.toml and run
`npx wrangler@4.177.0 deploy` to suspend intake. Emptying `ui.report_url`
keeps manual copy available in the app. Keep secrets out of app settings and source.

Each source IP selects a Durable Object by opaque ID. Only request times are stored
for the rolling limits of 3 in 10 minutes and 10 in 24 hours. An alarm clears idle
state after 24 hours. Keep request logging off and review abuse before scaling up.
