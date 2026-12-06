"""Web-app: profielen herkennen op een foto, met de bibliotheek en de zoekindex in Supabase."""
import os
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HIER)
for _p in (ROOT, os.path.join(ROOT, "onderzoek")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
