#!/bin/sh
# Copy the read-only public site (made by `python -m hunt export-site`) to wherever a web server serves it from.
# Settings come from the environment or .env next to docker-compose.yml:
#   DATA_DIR    the data folder (the site is in $DATA_DIR/site)
#   SITE_DEST   destination folder, e.g. a mounted network share (required; nothing happens without it)
#   SITE_MOUNT  optional mount point that must be mounted first (otherwise it is an empty local folder)
# Only copies an exported site (it carries export-site's marker file).
cd "$(dirname "$0")/.." || exit 1
[ -f .env ] && { set -a; . ./.env; set +a; }
[ -n "$SITE_DEST" ] || { echo "SITE_DEST not set; skipping"; exit 0; }
SRC="${DATA_DIR:?DATA_DIR not set}/site/"
if [ -n "$SITE_MOUNT" ]; then mountpoint -q "$SITE_MOUNT" || { echo "$SITE_MOUNT not mounted; skipping"; exit 0; }; fi
[ -f "$SRC/.asteroid-hunt-site" ] || { echo "no exported site yet; skipping"; exit 0; }
mkdir -p "$SITE_DEST"
# images first (nothing deleted yet), then the pages and data that point at them: a visitor never gets a page
# whose new images are not there yet (a "not found" can stay cached for a while)
mkdir -p "${SITE_DEST%/}/img"
rsync -rt --modify-window=2 "$SRC/img/" "${SITE_DEST%/}/img/" || exit 1
exec rsync -rt --delete --modify-window=2 "$SRC" "${SITE_DEST%/}/"
