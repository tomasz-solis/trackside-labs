#!/usr/bin/env bash
# The hourly run: forecasts first, then every finished race is measured once, then the public site
# gets the new data. Each is its own process, so a failure stops none of the others and none holds
# another's memory. The exit code is the worst of the three.
set -uo pipefail
year="${1:?give the season year}"

python scripts/warmup_precompute.py --year "$year" --require-db
forecasts=$?
python scripts/build_race_accounts.py --year "$year" --finished --store --next \
  --out data/processed/race_accounts
races=$?
site=0
if [ -n "${SITE_BUCKET:-}" ]; then
  # Every season since 2026: a season left out would count as lost.
  python scripts/export_site_data.py --year $(seq 2026 "$year") --publish
  site=$?
else
  echo "SITE_BUCKET is not set, so the public site is not updated."
fi
worst=$((forecasts > races ? forecasts : races))
exit $((worst > site ? worst : site))
