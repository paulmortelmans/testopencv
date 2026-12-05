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

## Onderzoek: voorbewerking voor scherpe contouren

`onderzoek/contouren_vergelijken.py` past een reeks voorbewerkingen toe op één foto en meet hoe
bruikbaar de randen daarna zijn voor contourdetectie. Doel: de beste voorbewerking kiezen voordat
de contouren geaccentueerd en de objecten uitgeknipt worden.

**Starten (Windows):** sleep een foto op **`vergelijk_contouren.bat`**. Zonder foto draait de demo.
Het overzicht opent vanzelf. Handmatig:

```bat
.venv\Scripts\python onderzoek\contouren_vergelijken.py foto.jpg
.venv\Scripts\python onderzoek\contouren_vergelijken.py --demo
.venv\Scripts\python onderzoek\contouren_vergelijken.py foto.jpg --gt randen.png --alleen origineel combi_snel combi_kwaliteit
```

De uitvoer komt in `<foto>_contouren\`: `overzicht.png` (per pijplijn het beeld met de randen eronder),
per pijplijn het beeld en de randkaart, en `metingen.csv` (opent direct in Excel).

| Pijplijn | Wat | OpenCV |
|---|---|---|
| `clahe` | lokaal contrast op L van Lab | `cv.createCLAHE` |
| `bilateraal`, `guided`, `nl_means`, `anisotroop` | randbehoudend ontruisen | `bilateralFilter`, `ximgproc.guidedFilter`, `fastNlMeansDenoisingColored`, `ximgproc.anisotropicDiffusion` |
| `rolling_guidance`, `mean_shift` | textuur binnen objecten wegvlakken | `ximgproc.rollingGuidanceFilter`, `pyrMeanShiftFiltering` |
| `unsharp` | klassiek verscherpen | `GaussianBlur` + `addWeighted` |
| `shock` | rand trapvormig maken zonder halo (Osher–Rudin) | eigen code, numpy |
| `combi_snel` | bilateraal → shock | |
| `combi_kwaliteit` | NL-means → rolling guidance → shock | |
| `combi_belichting` | NL-means → milde CLAHE → shock (voor ongelijk belichte foto's) | |

**Metingen.** Zonder referentie zijn het indicatoren: `rand_pct` (te hoog = valse randen door ruis of
textuur), `segmenten` en `gem_lengte` (minder, langere randstukken = doorlopende contouren) en
`randcontrast` (kleurgradiënt op de randen t.o.v. de rest). Met `--demo` of `--gt` komen er
`precision`, `recall` en `f1` bij: de vergelijking met de echte randen binnen `--tolerantie` pixels.
Een referentie maak je door de echte contouren met een zwarte lijn op een witte kopie van de foto te tekenen.

**Eerste bevinding (demo):** CLAHE of unsharp masking op een ruizige foto levert duizenden valse
randstukjes op (F1 ≈ 0,05). Eerst ontruisen, dan pas contrast of verscherping. `combi_snel` en
`combi_kwaliteit` geven de meest doorlopende contouren (7 à 9 randstukken).

## Onderzoek: meerdere foto's combineren

`onderzoek/meerdere_fotos.py` combineert meerdere opnames van dezelfde scène. Elke opname verandert
één ding (licht, tijd, positie van de objecten) en levert zo informatie die in één foto ontbreekt.

| Methode | Opnames | Wat je krijgt |
|---|---|---|
| `burst` | 2 of meer identiek | minder ruis (ideaal √N), na uitlijnen met ECC |
| `achtergrond` | lege ondergrond + scène | voorgrondmasker (ΔE in Lab, drempel uit de ruis) |
| `multiflash` | flits links, rechts, boven, onder (+ zonder flits) | dieptegrenzen (Raskar 2004): schaduwen langs dieptesprongen, opdruk telt niet mee |
| `multiflash` met 3+ richtingen | dezelfde | ook photometric stereo: normaalkaart en vormranden |
| `beweging` | voor en na een tikje tegen de tafel | grenzen tussen stukken die verschillend bewogen (optische flow, DIS) |

Met `--leeg` erbij maakt `multiflash` of `beweging` ook meteen een segmentatie: één kleur per object.

```bat
.venv\Scripts\python onderzoek\meerdere_fotos.py burst f1.jpg f2.jpg f3.jpg
.venv\Scripts\python onderzoek\meerdere_fotos.py achtergrond leeg.jpg scene.jpg
.venv\Scripts\python onderzoek\meerdere_fotos.py multiflash --links L.jpg --rechts R.jpg --boven B.jpg --onder O.jpg --omgeving zonder.jpg --leeg leeg.jpg
.venv\Scripts\python onderzoek\meerdere_fotos.py beweging voor.jpg na.jpg --leeg leeg.jpg
.venv\Scripts\python onderzoek\meerdere_fotos.py --demo
```

**Opname.** Statief, alles manueel (belichting, focus, witbalans), niets aanraken tussen de opnames.
*Links* betekent: de flits staat links van de lens zoals je het beeld bekijkt. Multi-flash werkt het best
met de flits dicht bij de lens (smalle schaduwen, weinig eigen schaduw op gebogen vlakken);
photometric stereo juist met lampen verder opzij (rond 45°). Zie de elevatiereeks hieronder.

**Demo.** `--demo` maakt een gesimuleerde scène (`onderzoek/simulatie.py`, hoogtekaart met Lambert-
shading en geworpen schaduwen): twee rakende kussens in exact dezelfde kleur, twee in elkaar gehaakte
ringen in dezelfde kleur, een doosje met opdruk. Uitvoer in `demo_meerdere_fotos\`. Resultaat (640×480;
*contact* = recall op de grenzen tussen twee objecten, *gescheiden* = objecten met IoU ≥ 0,8):

| Variant | Foto's | F1 randen | Contact | Gem. IoU | Gescheiden | Segmenten |
|---|---|---|---|---|---|---|
| 1 foto (combi_snel) | 1 | 0,52 | 0,84 | 0,70 | 3/5 | 42 |
| 1 foto, weinig licht | 1 | 0,55 | 0,90 | 0,75 | 4/5 | 39 |
| burst van 3, weinig licht | 3 | 0,51 | 0,84 | 0,72 | 4/5 | 43 |
| 1 foto + lege ondergrond | 2 | 0,41 | 0,84 | 0,70 | 3/5 | 39 |
| multi-flash (85°) + leeg | 6 | 0,58 | 0,80 | 0,90 | 5/5 | 5 |
| fotostereo (45°) + leeg | 6 | 0,40 | 0,97 | 0,92 | 5/5 | 5 |
| beweging + leeg | 3 | 0,19 | 0,72 | 0,73 | 3/5 | 4 |
| multi-flash + beweging + leeg | 8 | 0,58 | 0,95 | 0,86 | 4/5 | 6 |

Over drie andere ruiszaden (`--seed 1..3`) blijft het beeld gelijk: fotostereo 5/5 (IoU 0,92),
multi-flash 4 à 5/5 (IoU 0,90–0,91), één foto 3 à 4/5 met 40+ segmenten.

**Elevatie van het licht** (zelfde scène, 4 richtingen):

| Elevatie | Multi-flash F1 | Multi-flash contact | Fotostereo: mediane normaalfout |
|---|---|---|---|
| 45° | 0,10 | 0,12 | 1,4° |
| 70° | 0,40 | 0,43 | 2,5° |
| 80° | 0,62 | 0,58 | 4,6° |
| 85° | 0,75 | 0,74 | 9,0° |
| 88° | 0,72 | 0,68 | 21,2° |

**Bevindingen (simulatie, voorzichtig te lezen).**
- Meerdere *verschillende* opnames winnen het van één foto: 5 echte segmenten in plaats van 40+, en
  IoU 0,90–0,92 in plaats van 0,70.
- Photometric stereo was de betrouwbaarste methode om objecten te scheiden; multi-flash geeft de
  netste dunne contour. Ze vragen tegengestelde lamphoeken: kies per toepassing, of gebruik twee lampensets.
- Een burst haalt de ruis weg (+5,4 dB bij 3 foto's), maar scheidt geen objecten: de randen waren niet door ruis beperkt.
- Beweging werkt waar objecten textuur hebben; op de egale ringen faalt de optische flow.
- De lege ondergrond geeft een goed masker (IoU 0,90) en houdt het gat van een ring open.
- De parameters zijn afgesteld op deze ene gesimuleerde scène, die mat is en geen spiegelingen heeft.
  Echte foto's zijn de volgende test.

## Onderzoek: aluminium profielen in kopzicht

`onderzoek/profielen.py` simuleert een kopzichtfoto van acht verzonnen profielen (geen tekeningen van
een fabrikant): kader, vleugel, glaslat (in de vleugel geklikt), tussenstijl, koker, dorpel, U-profiel en
een hoekprofiel dat in het U-profiel staat. Ze staan 300 mm hoog rechtop op een werkbank; de camera
hangt 500 mm boven de kopse kanten. Door de kamers zie je de werkbank in de diepte. De scène is
herbelichtbaar: ringflits, flits links/rechts/boven/onder onder een gekozen hoek (met schaduwen in de
kamers), alleen omgevingslicht, lege werkbank, en een tikje tegen de bundel.

`onderzoek/profielen_testen.py` draait alle methodes erop (uitvoer in `demo_profielen\`):

```bat
.venv\Scripts\python onderzoek\profielen_testen.py
```

Twee nieuwe bouwstenen voor dunwandige profielen:
- **massief materiaal** (`massief_uit_flitsen`): een pixel is kopse kant als hij in geen enkele van de
  vier lampfoto's in de schaduw valt. De bodem van een kamer ligt 300 mm dieper en valt bij schuin licht
  altijd in de schaduw van de wanden. Zo zijn een zwarte polyamide strip en een donkere kamer, die in één
  foto even donker zijn, toch uit elkaar te houden.
- **naden** (`naden`): de dunne donkere lijn waar twee zaagsneden tegen elkaar staan (black-hat met 5×5),
  plus **segmenteer_massief**: kernen = massief zonder naden, twee keer eroderen (breekt puntcontacten),
  watershed binnen het massief.

Resultaat (1600×1200, 4 px/mm, 8 profielen; *gescheiden* = ≥ 90 % van het profiel binnen 2 px van één
segment en omgekeerd):

| Variant | Foto's | Gescheiden | Samengevoegd |
|---|---|---|---|
| 1 foto (combi_snel) | 1 | 3/8 | vleugel + glaslat |
| 1 foto + lege werkbank | 2 | 3/8 | vleugel + glaslat |
| multi-flash 85° + leeg | 7 | 0/8 | drie groepen |
| fotostereo 45° + leeg | 7 | 0/8 | alles |
| lampen 45° (massief) + leeg, zonder naden | 7 | 0/8 | alles |
| **lampen 45° + leeg + naden** | 7 | **6/8** | vleugel + tussenstijl (via twee dichtingen) |
| beweging + leeg | 3 | 1/8 | vleugel + glaslat |
| lampen 45° + naden + beweging | 8 | 6/8 | geen (koker en U-profiel niet correct) |

Over drie ruiszaden: 6/8 voor *lampen + naden*, 5 à 6/8 met beweging erbij.

**Bevindingen (simulatie).**
- De lege werkbank alleen geeft geen bruikbaar masker: door de kamers zie je dezelfde werkbank, iets
  donkerder, dus de kamers vallen er half in (IoU 0,28–0,58).
- Schuin licht (45°) onder vier richtingen geeft het massieve materiaal betrouwbaar (IoU 0,82; de rest is
  1 px aan de randen van wanden van 8 px). Anders dan bij gewone voorwerpen is hier een *lage* lamphoek beter:
  de kopse kanten liggen allemaal in één vlak, dus schuin licht geeft daar geen schaduw, alleen in de diepte.
- Photometric stereo heeft hier niets te zoeken: alle kopse kanten zijn vlak en evenwijdig.
- Profielen die tegen elkaar staan, scheid je alleen via de naad. Contact via twee zwarte dichtingen
  (vleugel–tussenstijl) geeft geen zichtbare naad en blijft samen. Beweging lost dat op als de twee
  verschillend bewegen.
- De naad is in de simulatie een afgeschuind randje van ~0,1 mm per profiel. Of die op echte zaagsneden
  even zichtbaar is (bramen, olie, spiegeling), moet een echte foto uitwijzen.

## Onderzoek: herkennen met descriptor, gedeelde schaal en hoeken in mm

`onderzoek/descriptor.py` berekent `vorm_v1` (232 waarden, 10 blokken met de gewichten uit
`descriptor_versie` in Supabase) volgens de v3-specificatie in Notion. Het is een eigen implementatie:
de code van het prototype dat de twee vectoren in Supabase maakte, staat niet in de `provision`-repository.

`onderzoek/herkenning.py` herkent de profielen op de testfoto tegen een bibliotheek van 14 "DXF's":
de 8 profielen en 6 lastige varianten (kader 105 %, dorpel 95 %, U-profiel 40×35 = dezelfde vormen in een
andere maat; vleugel met wanden van 1,4 mm; koker 60×45; hoekprofiel 40×20).

```bat
.venv\Scripts\python onderzoek\herkenning.py [--seed 0]
```

1. Per segment de vector, kandidaten op cosinusafstand en beeldverhouding (±15 %).
2. Overlay met vrije schaal en 8 oriënteringen, daarna chamfer-verfijning (gemiddelde afstand van de
   profielranden tot de segmentranden; binnen- en buitenranden samen). Een goede overlay = ankerpunt.
3. Schaal: ankerpunten wegen naar hun grootte. Tegenstrijdige hypothesen (bv. kader of kader 105 %)
   worden allebei uitgeprobeerd; de schaal die de meeste profielen verklaart, wint.
4. Met de schaal: elk volledig segment op maat (±8 %) en overlay controleren.
5. Wat overblijft (samengevoegd of onvolledig): hoekpunten met hun twee randlengtes in mm en de hoek
   ertussen vergelijken met de bibliotheek, stemmen voor een houding, overlay ≥ 90 %, kiezen op de
   chamfer, het profiel aftrekken en de rest opnieuw zoeken.
6. De schaal opnieuw schatten uit alle herkende profielen.

Resultaat op 4 ruiszaden: **8/8 profielen juist herkend**, schaal 3,983–3,989 px/mm (echt 4,000; fout
−0,3 à −0,4 %). Met alleen de vector (zonder schaal): 1 à 3 van 8. Vleugel, tussenstijl en U-profiel
worden gevonden via de hoeken in mm, uit segmenten waarin ze met een ander profiel samenzaten.
`herkenning.png` toont elk herkend profiel met zijn DXF-contour in kleur. Daarnaast tekent het script de
DXF van elk herkend profiel uit de vectorgeometrie op fotoschaal, in de gevonden houding (de foto blijft
onaangeroerd) en maakt drie tekeningen: `dxf_tekening.png` (de DXF's op fotoschaal, polyamide gearceerd),
`dxf_op_foto.png` (de foto met de DXF-rasters) en `dxf_rest.png` (wat overblijft na aftrekken: grijs =
verklaard, rood = alleen op de foto, blauw = alleen in de DXF). Op de testscène ligt 99,2–100 % van elk
profiel op de foto; wat overblijft zijn de dichtingen (niet in een DXF) en een randje van gemiddeld
0,20 mm door de onscherpte bij 4 px/mm.

Bevindingen:
- De vector alleen onderscheidt geen vormen die alleen in maat verschillen (kader / kader 105 %) en hier
  ook niet koker 60×40 / 60×45. De absolute maat na de schaalbepaling wel.
- Een klein profiel (glaslat) geeft een schaal die tot 3 % afwijkt; daarom wegen grote ankerpunten zwaarder.
- Met alleen dubbelzinnige ankerpunten (kader of kader 105 %) beslist het aantal verklaarde profielen.
  Op één testzaad verklaarde de foute schaal (−5 %) toch 7 van de 8 profielen tegen 8 voor de juiste: de
  marge is klein, dus een vaste opstelling of een referentiemaat blijft een goede veiligheid.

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
onderzoek/              onderzoeksscripts: contouren_vergelijken.py, meerdere_fotos.py, simulatie.py,
                        profielen.py, profielen_testen.py, descriptor.py, herkenning.py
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
