#!/usr/bin/env bash
# Start de web-app in een Codespace (zelfde serverinstellingen als online: een sessie per gebruiker).
cd "$(dirname "$0")/.."
if ! python -c "import cv2, flask, gunicorn" 2>/dev/null; then
  echo "Pakketten installeren..."
  pip install --no-cache-dir -q -r requirements-server.txt
fi
# Publieke sleutel van provision-dev (sb_publishable_..., mag publiek zijn: RLS en aanmelding beschermen de gegevens).
# Een Codespaces-secret SUPABASE_KEY (GitHub -> Settings -> Codespaces -> Secrets) gaat voor.
export SUPABASE_KEY="${SUPABASE_KEY:-sb_publishable_S3qZVYFRP2paOqa9sjlrWA_XiGpVhIW}"
# De sessiecookies blijven geldig zolang deze Codespace bestaat.
GEHEIM_BESTAND="$HOME/.herkenning_geheim"
[ -f "$GEHEIM_BESTAND" ] || python -c "import secrets; print(secrets.token_hex(32))" > "$GEHEIM_BESTAND"
export HERKENNING_GEHEIM="$(cat "$GEHEIM_BESTAND")"
echo
echo "Profielherkenning start op poort ${HERKENNING_POORT:-8000}."
echo "Open de app via het tabblad PORTS (rechtsklik > Open in Browser)."
echo "Delen met iemand anders: rechtsklik op de poort > Port Visibility > Public."
echo
exec gunicorn --workers 1 --threads 8 --timeout 180 --bind "0.0.0.0:${HERKENNING_POORT:-8000}" "webapp.app:maak_app()"
