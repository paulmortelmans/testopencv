# Online versie van de web-app (foto herkennen + DXF opladen).
# Render bouwt dit automatisch (zie render.yaml). Lokaal proberen:
#   docker build -t profielherkenning .
#   docker run -p 8000:8000 -e SUPABASE_URL=... -e SUPABASE_KEY=... -e HERKENNING_GEHEIM=iets-lang -e HERKENNING_HTTPS=0 profielherkenning
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HERKENNING_SERVER=1 \
    PORT=8000

WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY . .
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
# Eén proces (de sessies staan in het geheugen), meerdere threads; een herkenning mag even duren.
CMD gunicorn --workers 1 --threads 8 --timeout 180 --bind 0.0.0.0:${PORT} "webapp.app:maak_app()"
