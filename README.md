# Foto verbeteren – OpenCV-testapp

Windows-app (Python + Tkinter) om de beeldfuncties van OpenCV uit te proberen op je eigen foto's.
Je opent een foto, klikt links op een functie, stelt rechts de parameters in en ziet het resultaat
meteen op de foto. Met **Toepassen** voeg je de bewerking toe en kun je verder stapelen.

## Installeren en starten (Windows)

1. Installeer **Python 3.10 of nieuwer** via [python.org](https://www.python.org/downloads/windows/)
   (vink *Add python.exe to PATH* aan; Tkinter zit standaard in die installatie).
2. Dubbelklik **`start.bat`**. De eerste keer maakt die een virtuele omgeving (`.venv`) en installeert de
   pakketten. Daarna start de app direct.

Handmatig:

```bat
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

### Losse .exe maken (optioneel)

Dubbelklik **`build_exe.bat`**. Het resultaat staat in `dist\FotoVerbeteren\FotoVerbeteren.exe`.
Kopieer de hele map `dist\FotoVerbeteren` als je de app op een andere pc wilt gebruiken.

## Gebruik

| Actie | Hoe |
|---|---|
| Foto openen | **Openen…** of `Ctrl+O` (jpg, png, tif, bmp, webp) |
| Functie kiezen | Klik op een knop in de linkerkolom |
| Parameters | Schuifregelaars, keuzelijsten en vinkjes rechts. Het voorbeeld werkt zich vanzelf bij |
| Vergelijken | **Weergave**: *Na*, *Voor* of *Voor \| Na* naast elkaar |
| Bewerking vastleggen | **Toepassen** of `Ctrl+Enter`. Dit rekent op volle resolutie |
| Terug | **Ongedaan maken** (`Ctrl+Z`) of **Terug naar origineel** |
| Bewaren | **Opslaan als…** (`Ctrl+S`) slaat alle *toegepaste* stappen op |
| Recept bewaren | **Stappen exporteren…** schrijft alle stappen + parameters naar JSON |

**Snelheid:** het live voorbeeld rekent op een verkleinde versie (max. 1600 px) zodat schuiven vlot gaat.
Vink *Voorbeeld op volle resolutie* aan om exact het eindresultaat te zien. Instellingen in pixels
(kernelgroottes, minimale oppervlakte) wegen in het verkleinde voorbeeld zwaarder dan in het eindresultaat.
De berekening loopt op de achtergrond, dus de interface blijft reageren tijdens trage functies
zoals *Non-local means* of *Skelet*.

## Functies

### Belichting en contrast
| Knop | OpenCV | Parameters |
|---|---|---|
| Helderheid / contrast | `cv.convertScaleAbs` | contrast (alpha), helderheid (beta) |
| Gammacorrectie | `cv.LUT` | gamma |
| Histogram-egalisatie | `cv.equalizeHist` | helderheidskanaal of elk kleurkanaal |
| CLAHE (lokaal contrast) | `cv.createCLAHE` | clip-limiet, tegels |
| Normaliseren | `cv.normalize` | minimum, maximum, per kanaal |

### Kleur
| Knop | OpenCV | Parameters |
|---|---|---|
| Witbalans | `cv.xphoto.createSimpleWB / GrayworldWB / LearningBasedWB` | methode, verzadigingsdrempel, percentiel |
| Verzadiging | `cv.cvtColor` (HSV) | factor |
| Kleurruimte / kanaal | `cv.cvtColor` | grijs, LAB- of HSV-kanaal |

### Ruis verwijderen
| Knop | OpenCV | Parameters |
|---|---|---|
| Gemiddelde (blur) | `cv.blur` | kernelgrootte |
| Gaussian blur | `cv.GaussianBlur` | kernelgrootte, sigma |
| Mediaan | `cv.medianBlur` | kernelgrootte |
| Bilateraal filter | `cv.bilateralFilter` | diameter, sigma kleur, sigma ruimte |
| Non-local means | `cv.fastNlMeansDenoisingColored` | sterkte, sterkte kleur, template-, zoekvenster |
| BM3D | `cv.xphoto.bm3dDenoising` | sterkte (zie *Beperkingen*) |
| Guided filter | `cv.ximgproc.guidedFilter` | straal, eps |
| Anisotrope diffusie | `cv.ximgproc.anisotropicDiffusion` | alpha, K, iteraties |

### Scherpte en detail
| Knop | OpenCV | Parameters |
|---|---|---|
| Unsharp mask | `cv.GaussianBlur` + `cv.addWeighted` | straal, hoeveelheid |
| Verscherpingskernel | `cv.filter2D` | sterkte |
| Detail versterken | `cv.detailEnhance` | sigma ruimte, sigma bereik |
| Randbehoudend filter | `cv.edgePreservingFilter` | filtertype, sigma ruimte, sigma bereik |

### Grootte, herstel en HDR
| Knop | OpenCV | Parameters |
|---|---|---|
| Schalen | `cv.resize` | factor, interpolatie |
| Beeldpiramide | `cv.pyrDown` / `cv.pyrUp` | richting, stappen |
| Super-resolutie (AI) | `cv.dnn_superres` | model, factor, modelbestand |
| Inpainting | `cv.inpaint` | heldere/donkere vlekken, drempel, maskervergroting, straal, methode |
| Exposure fusion (HDR) | `cv.createMergeMertens` | belichtingsverschil, gewichten |
| Tonemapping | `cv.createTonemap`, `…Drago`, `…Reinhard`, `…Mantiuk` | operator, gamma, verzadiging, intensiteit |
| JPEG-kwaliteit | `cv.imencode` / `cv.imdecode` | kwaliteit (toont ook bestandsgrootte) |

### Contouren – voorbewerking
| Knop | OpenCV | Parameters |
|---|---|---|
| Drempel (threshold) | `cv.threshold` | drempel, type, Otsu |
| Adaptieve drempel | `cv.adaptiveThreshold` | methode, blokgrootte, C, omkeren |
| Canny-randen | `cv.Canny` | drempel 1 en 2, apertuur, L2-gradiënt |
| Sobel / Scharr | `cv.Sobel` / `cv.Scharr` | richting, kernelgrootte |
| Laplaciaan | `cv.Laplacian` | kernelgrootte (toont ook scherptescore) |
| Morfologie | `cv.morphologyEx`, `cv.dilate`, `cv.erode`, `cv.getStructuringElement` | bewerking, vorm, grootte, iteraties, invoer |
| Skelet (thinning) | `cv.ximgproc.thinning` | methode, achtergrond + binarisatie |

### Contouren – vinden en analyseren
Al deze functies hebben dezelfde **binarisatie-instellingen** (Otsu, vaste drempel, adaptief of Canny,
eventueel omgekeerd) en een **minimale oppervlakte** om kleine stukjes weg te filteren.

| Knop | OpenCV | Extra parameters |
|---|---|---|
| Contouren tekenen | `cv.findContours`, `cv.drawContours` | zoekmodus, puntbenadering, lijndikte, achtergrond |
| Vormanalyse | `approxPolyDP`, `boundingRect`, `minAreaRect`, `boxPoints`, `minEnclosingCircle`, `fitEllipse`, `convexHull`, `convexityDefects`, `isContourConvex`, `contourArea`, `arcLength`, `moments`, `HuMoments` | weergave, epsilon, min. diepte inham |
| Vormen vergelijken | `cv.matchShapes` | methode, drempel gelijkenis |
| Punt in contour | `cv.pointPolygonTest` | rasterstap, afstand meten |
| Samenhangende componenten | `cv.connectedComponentsWithStats` | connectiviteit, kleurdekking |

In het **Info**-vak verschijnen meetwaarden, zoals het aantal contouren en per contour de oppervlakte,
omtrek, convexiteit en het aantal hoekpunten.

## Beperkingen

- **BM3D** zit niet in de standaard pip-versie van OpenCV (het is een *nonfree*-algoritme). De knop staat
  erbij, maar is gemarkeerd als *n.v.t.* Hij werkt alleen met een eigen OpenCV-build met `OPENCV_ENABLE_NONFREE`.
- **Super-resolutie** heeft een apart modelbestand nodig (bv. `ESPCN_x4.pb`, `FSRCNN_x2.pb`, `EDSR_x4.pb`,
  `LapSRN_x8.pb`). Zie `modules/dnn_superres` in [opencv_contrib](https://github.com/opencv/opencv_contrib).
  Model en factor moeten bij het bestand passen.
- **Exposure fusion** maakt de donkere en lichte versie zelf uit één foto. Met een echte belichtingsreeks is het resultaat beter.

## Projectstructuur

```
main.py                 start de app
fotolab/operations.py   alle bewerkingen + parameterdefinities (knoppen worden hieruit opgebouwd)
fotolab/session.py      werkbeeld, geschiedenis, voorbeeld, opslaan (los van de interface)
fotolab/app.py          Tkinter-interface
tests/                  pytest-tests
```

Een nieuwe functie toevoegen: schrijf de functie in `operations.py` en voeg een `Operation(...)` toe aan
de lijst `OPERATIONS`. De knop en de parameterregelaars verschijnen dan vanzelf.

## Tests

```bat
.venv\Scripts\pip install pytest
.venv\Scripts\python -m pytest
```

Dit test elke functie met de standaardwaarden, de minimum- en maximumwaarden en alle keuzes. Ook wordt
gecontroleerd dat de invoerfoto nooit gewijzigd wordt. `tests/test_app.py` start de echte interface en
wordt overgeslagen als er geen scherm of Tkinter beschikbaar is.
