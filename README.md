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

## Web-app: profielen herkennen met Supabase

`webapp/` is een web-interface rond `onderzoek/herkenning.py`. Je laadt een kopzichtfoto op en volgt de stappen
van de zoektocht live. Elk herkend profiel wordt op de foto aangeduid (DXF in kleur en een nummer) en komt in een
overzicht met artikelnummer, omschrijving en aantal, met een link naar de DXF in Supabase Storage.

**Starten (Windows):** kopieer `.env.example` naar `.env`, vul de publieke sleutel in en dubbelklik
**`start_web.bat`**. De app opent op `http://127.0.0.1:5000`. Handmatig: `.venv\Scripts\python -m webapp`.
Zonder `SUPABASE_URL` draait de app offline met de testbibliotheek uit `tests/data`: twee verzonnen profielen
(`tests/voorbeeld_dxf.py`, opnieuw te maken met `python tests/data/maak_testbibliotheek.py`). Er staan bewust geen
tekeningen of geometrie van een fabrikant in deze (publieke) repository.

**Aanmelden.** Met je Supabase-account (e-mail en wachtwoord, in de browser of in `.env`): RLS bepaalt welke
klant en profielen je ziet. Of met `SUPABASE_SERVICE_KEY` in `.env` (geheim, alleen lokaal).

**Opnames.** Eén foto volstaat: frontaal belicht, camera recht boven de kopse kanten. Optioneel, vanaf hetzelfde
statief: lege werkbank, alleen omgevingslicht en vier lampfoto's (links, rechts, boven, onder, schuin licht).
Met de vier lampfoto's scheidt de app polyamide en (holle) kamers via de schaduwen; met één foto via de grijswaarden
(aluminium helder, polyamide zwarter dan de werkbank, een strip is smal). Grote foto's worden voor de verwerking
verkleind tot 2000 px (`HERKENNING_MAX_ZIJDE`). Met **Testfoto** maakt de app een gesimuleerde foto met de echte
DXF-geometrie uit de bibliotheek.

**Wat de app in Supabase gebruikt** (`webapp/sql/20261206_herkenning_vorm_v1_ocv.sql`, toegepast op provision-dev):

| Object | Rol |
|---|---|
| `profiel_bibliotheek(klant)` | profiel, omschrijving, actieve geometrie als GeoJSON (mm), rollen van de delen, kenmerken, bronbestand (DXF in Storage), vector |
| `descriptor_versie` `vorm_v1_ocv` | eigen versie naast de prototypeversie `vorm_v1`: zelfde blokken en gewichten, berekend met `onderzoek/descriptor.py`, dus vergelijkbaar met fotosegmenten |
| index `profiel_descriptor_vorm_v1_ocv_hnsw` | HNSW op cosinusafstand voor `vorm_v1_ocv` |
| `zoek_profielen_vorm_v1_ocv(...)` | kandidaten op vector, met filters op beeldverhouding (±15 %) of breedte en hoogte in mm (±8 %) |
| `bewaar_profiel_descriptor(...)` | vector bewaren: alleen beheerder van de klant of service role, nooit `vorm_v1` |
| Storage `bronbestanden` | de originele DXF, via een ondertekende link (10 minuten) |

De rol van elk deel (aluminium of polyamide) komt uit `profiel_onderdeel` als die gevuld is, anders uit
`kwaliteit.onderdelen` (zelfde volgorde als de delen van de samengestelde geometrie). Profielen zonder actuele vector
in Supabase worden lokaal vergeleken en samengevoegd met de resultaten van de index; een beheerder kan hun vector
met één klik bewaren.

**De stappen in de interface:** opnames inlezen → segmentatie → vector per segment → kandidaten in Supabase (vector +
beeldverhouding) → overlay met vrije schaal (ankerpunten) → gedeelde schaal → op maat zoeken in Supabase (breedte en
hoogte) → samengevoegde segmenten via hoeken in mm → schaal herschatten → DXF op de foto tekenen.
Verschillen met het onderzoeksscript: tot 8 kandidaten in plaats van 5 en een ankerpunt mag een vectorafstand tot
0,6 hebben (was 0,35). Bij de echte Reynaers-profielen is de overlay veel scherper dan de vector (overlay 0,99,
randafstand 0,4 px bij vectorafstand 0,41); de overlay en de randafstand blijven even streng.

**Resultaat in simulatie** (5 profielen 008.0192.XX en 008.0525.XX, waarvan twee tegen elkaar, 5 ruiszaden):
5/5 juist met één foto en 5/5 met de volledige set, schaal binnen 0,3 %. Echte foto's zijn de volgende test.
Bekend: de holte in de polyamide strips van 008.0525.XX is op één foto niet van de strip te onderscheiden en telt
als "niet verklaard" materiaal.

## Web-app: DXF opladen

Tab **DXF opladen** in dezelfde web-app. Je laadt een DXF-doorsnede op en volgt twee vakken naast elkaar:

- **Berekening**: elke stap met al zijn meldingen (DXF lezen, onderdelen en rollen, rasteren, kenmerken, vorm_v1 per
  blok, vergelijken met de bibliotheek, Storage, database), daaronder de vector als staafjes per blok en de doorsnede.
- **Databasevelden**: per tabel (`Storage`, `bronbestand`, `profiel`, `profiel_geometrie`, `profiel_onderdeel`,
  `profiel_kenmerken`, `profiel_descriptor`) elk veld met zijn waarde en uitleg. Een veld is eerst *berekend* en na het
  wegschrijven *opgeslagen*, met wat Supabase teruggeeft (id's, `aspect`, `gewicht_alu_kg_m`).

**DXF lezen** (`webapp/dxf_lezer.py`, Python-versie van de DXF-kern van de profielviewer, zonder extra pakketten):
blokken (genest), LINE, ARC, CIRCLE, ELLIPSE, (LW)POLYLINE met bulge, SPLINE en HATCH. Lijnen op de profiellaag
(`RI-PROFILE`) worden per blok tot gesloten lussen gekoppeld en genest (gaten = kamers). De rol per onderdeel volgt
`klant_dxf_regel` in dezelfde volgorde als `dxf_rol()`: eerst de arceringslaag (`RI-HATCH-PI` = polyamide), dan de
bloknaam (`0E5%` buitenschaal, `0I5%` binnenschaal), anders aluminium. Eenheid uit `$INSUNITS` (0 = mm).
Op de twee Reynaers-DXF's geeft dat exact dezelfde onderdelen, rollen en oppervlaktes als de profielviewer.

**Berekenen:** de onderdelen gaan als GeoJSON door `bibliotheek.profiel_uit_rij()` en `herkenning.rasteriseer_profiel()`,
dus precies hetzelfde raster (10 px/mm) als de herkenning gebruikt. Daarop `descriptor.vorm_v1()` (232 waarden) en
`descriptor.kenmerken()`. `profiel_kenmerken` komt waar het kan exact uit de DXF (breedte en hoogte = grootste en
kleinste zijde van het kader, oppervlaktes uit de veelhoeken); omtrek, wanddikte (5e percentiel, mediaan, 95e
percentiel), kamers en de kamergraaf uit het raster.

**Opslaan** gebeurt in twee delen: de DXF in Storage (`bronbestanden/<klant>/dxf/<leverancier>/<serie>/<naam>-<sha8>.dxf`,
niet opnieuw als dezelfde sha256 er al staat) en daarna `importeer_dxf_profiel()`, dat alle tabellen in één transactie
vult. Mislukt die, dan haalt de app het net opgeladen bestand weer weg. Bestaat het artikelnummer al, dan worden de
profielvelden bijgewerkt en wordt de nieuwe geometrie de actieve (de oude blijft, inactief). De vector komt in versie
`vorm_v1_ocv`; de prototypevectoren `vorm_v1` worden nooit overschreven. Na het opslaan herlaadt de bibliotheek, zodat
het profiel meteen herkend kan worden. **Alleen berekenen** slaat niets op (offline altijd zo).

**Rechten** (`webapp/sql/20261206_dxf_import.sql`, toegepast op provision-dev): opslaan mag een *beheerder* van de klant
(`klant_gebruiker.rol = 'beheerder'`) of de service-role key. Een lezer krijgt een duidelijke fout en er blijft niets
achter.

Iemand beheerder maken (SQL Editor van Supabase; de waarden `'lezer'` en `'beheerder'` zijn vast, de kolom aanvaardt
geen andere). Daarna in de app afmelden en opnieuw aanmelden.

```sql
UPDATE public.klant_gebruiker
SET rol = 'beheerder'
WHERE user_id = (SELECT id FROM auth.users WHERE email = 'naam@voorbeeld.be')
  AND klant_id = (SELECT id FROM public.klant WHERE code = 'reynaers');
```

## Web-app in GitHub Codespaces

Zonder iets te installeren: de app draait in een Codespace (een computer in de cloud van GitHub) en start vanzelf.
De instellingen staan in `.devcontainer/`.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/paulmortelmans/testopencv?ref=dxf-import)

1. Op GitHub: **Code** → tab **Codespaces** → **Create codespace on dxf-import** (of op `main` na het samenvoegen),
   of klik op de knop hierboven.
2. De eerste keer worden de pakketten geïnstalleerd (enkele minuten). Daarna start de app in de terminal *app* en
   opent ze in een nieuw tabblad. Gebeurt dat niet: tabblad **PORTS** → poort 8000 *Profielherkenning* → rechtsklik →
   **Open in Browser**.
3. Meld je aan met je Supabase-account. Opslaan kan, zoals altijd, alleen een beheerder van de klant.

**Delen.** De link van poort 8000 is standaard privé: alleen jij (aangemeld op GitHub) kan ze openen. Om ze aan
iemand anders te geven: rechtsklik op de poort → **Port Visibility** → **Public**, en kopieer de link. Iedereen met de
link ziet dan het aanmeldscherm; zonder Supabase-account kan je niets.

**Let op.** Een Codespace stopt na 30 minuten zonder activiteit; de link werkt dan niet meer tot je de Codespace
opnieuw opent (github.com → **Codespaces**). Een gratis GitHub-account heeft 120 core-uren per maand, dat is 60 uur
met de standaardcomputer van 2 cores. Een Codespace die je niet meer nodig hebt, verwijder je op github.com/codespaces.
Voor een vaste link die altijd werkt: zie hieronder (Render).

## Web-app online (Render)

Dezelfde app kan op een server draaien, zodat je ze met een gewone link opent (ook Hans, zonder `start_web.bat`).
Daarvoor staan in de repository een `Dockerfile`, `requirements-server.txt` (OpenCV zonder schermbibliotheken,
gunicorn) en een Render-blueprint `render.yaml`.

**Eenmalig instellen**

1. Maak een account op [render.com](https://render.com) en koppel je GitHub-account.
2. Render → **New** → **Blueprint** → kies de repository `testopencv` en de branch (`main`, of `dxf-import` zolang
   pull request #3 niet samengevoegd is).
3. Render vraagt `SUPABASE_KEY`: plak de publieke sleutel (`sb_publishable_...`, Supabase → Project Settings → API Keys).
   `HERKENNING_GEHEIM` maakt Render zelf aan.
4. **Apply**. Na het bouwen (eerste keer ±5 minuten) staat de app op `https://profielherkenning.onrender.com`
   (of een gelijkaardige naam die Render toont).

Elke push naar de gekozen branch zet automatisch een nieuwe versie online.

**Wat anders is dan lokaal** (`HERKENNING_SERVER=1`)

- Elke browser krijgt zijn eigen sessie: wie zich aanmeldt, ziet alleen zijn eigen aanmelding, bibliotheek en
  zoekacties. Een sessie zonder activiteit vervalt na 12 uur. Na een herstart van de server meld je je opnieuw aan.
- De service-role key wordt op de server nooit gebruikt, ook niet als hij ingesteld is: opslaan kan alleen wie als
  beheerder van de klant is aangemeld.
- Sessiecookies alleen over https (`HERKENNING_HTTPS=0` om de serverversie lokaal zonder https te proberen).
- `/gezond` voor de controle van Render.

**Kosten en geheugen.** Het gratis plan slaapt na 15 minuten zonder bezoek; de eerste aanvraag daarna duurt ongeveer
een minuut. Een betaald plan blijft altijd aan. De herkenning op grote foto's vraagt het meeste geheugen; krijg je
fouten door geheugengebrek, verklein dan `HERKENNING_MAX_ZIJDE` (bv. 1600) of kies een plan met meer geheugen.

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
webapp/                 web-app (Flask): app.py, taak.py (stappen), segmentatie.py, bibliotheek.py
                        (Supabase-geometrie, vectoren, zoeker), supabase_client.py, demo.py, sql/,
                        dxf_lezer.py (DXF inlezen), dxf_import.py (DXF berekenen en opslaan)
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
