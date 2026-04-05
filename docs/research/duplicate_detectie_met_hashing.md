# Learning Story: Duplicate Detection met Hashing

**Sprint**: 2

**Auteur**: Idil Yilmaz

**Gekoppelde user story**: Als gebruiker wil ik dat gedupliceerde afbeeldingen automatisch worden gedetecteerd en uitgesloten, zodat de dataset geen redundante data bevat.

## Beschrijving

In deze learning story onderzoek ik hoe afbeeldingsduplicaten betrouwbaar gedetecteerd kunnen worden in een dataset van kleding-segmentatie afbeeldingen. Ik kijk naar het verschil tussen exacte hashing (MD5) en perceptual hashing (phash), en wanneer welke aanpak geschikt is.

Daarnaast onderzoek ik hoe een hash-index efficiënt opgeslagen en bijgehouden kan worden naarmate de dataset groeit.

### Het doel

Een aanpak kiezen die betrouwbaar duplicaten detecteert en snel genoeg is voor gebruik op de Pi zonder het integratieproces significant te vertragen.

## Analyse: Waarom is duplicate detection nodig?

Bij het opbouwen van onze dataset komen afbeeldingen uit verschillende bronnen. Zonder controle kunnen dezelfde afbeeldingen meerdere keren in de dataset terechtkomen. Dit veroorzaakt problemen, zoals:

- **Data leakage**: als dezelfde afbeelding in zowel de train- als test-split zit, zijn evaluatieresultaten onbetrouwbaar.
- **Onnodig trainingstijd**: het model traint op redundante data zonder iets nieuws te leren.
- **Opslagruimte**: dubbele bestanden nemen ruimte in op de Pi, waar opslag beperkt is.

Er zijn twee soorten duplicaten die gedetecteerd moeten worden:

1. **Exacte duplicaten**: identieke bestanden (zelfde bytes), mogelijk met een andere bestandsnaam.
2. **Visueel identieke duplicaten**: afbeeldingen die er hetzelfde uitzien maar technisch anders zijn (bijv. opnieuw opgeslagen als andere kwaliteit, licht gecropte versie).

## Adviseren: welke aanpak en waarom?

### Hashing-methode: MD5 vs perceptual hash (phash)

|  | MD5 | Perceptual hash (phash) |
| -- | -- | -- |
| Wat het detecteert | exact identieke bestanden | visueel gelijkaardige afbeeldingen |
| Snelheid | zeer snel (file bytes) | langzamer (vereist image decoding) |
| False positives | geen | mogelijk bij zeer eenvoudige afbeeldingen |
| False negatives | mist visuele duplicaten | mist bestanden met identieke bytes maar andere metadata |

### Keuze: beide combineren.

**MD5** vangt exacte kopieën snel op. **Phash** vangt visuele duplicaten die MD5 mist. Door MD5 eerst te checken en alleen bij unieke MD5 de phash te berekenen, blijft het snel. De duurdere phash-berekening wordt alleen uitgevoerd als het nodig is.

### Threshold voor perceptual hashing

Phash vergelijkt afbeeldingen via Hamming distance: hoe lager het getal, hoe meer de afbeeldingen op elkaar lijken.

| Distance | Betekenis |
| -- | -- |
| 0 | visueel identiek |
| 1–5 | zeer vergelijkbaar (lichte compressie, resize) |
| 6–10 | mogelijk gerelateerd |
| 10+ | waarschijnlijk verschillend |

### Keuze: threshold van 5.

Dit vangt lichte variaties op (hercompressie, kleine crops) zonder te veel false positives. Deze waarde kan later aangepast worden als we te veel of te weinig detecties zien.

### Hash-index opslag: JSON vs SQLite

|  | JSON | SQLite |
| -- | -- | -- |
| Complexiteit | simpel, geen extra dependencies | vereist sqlite3 kennis |
| Snelheid bij kleine datasets | snel genoeg | iets sneller door indexing |
| Leesbaarheid | direct te openen en te inspecteren | vereist tool |
| Schaalbaarheid | traag bij 100k+ entries | goed schaalbaar |

### Keuze: JSON.

Onze dataset is (op het moment) klein genoeg dat JSON prima werkt. Het is makkelijk te debuggen (gewoon openen in een editor) en vereist geen extra dependencies. Als de dataset groeit, kan dit later naar SQLite gemigreerd worden.

### Library: imagehash vs eigen implementatie

|  | imagehash | eigen implementatie |
| -- | -- | -- |
| Betrouwbaarheid | bewezen, breed gebruikt | risico op fouten |
| Onderhoud | community-maintained | zelf onderhouden |
| Features | phash, ahash, dhash, whash | alleen wat je zelf bouwt |
| Dependencies | Pillow, numpy, pywavelets | alleen Pillow |

### Keuze: imagehash.

Het is een gevestigde library met meerdere hash-algoritmen. Phash is het meest geschikt voor onze use case omdat het robuust is tegen kleine visuele veranderingen.

## Ontwerp: structuur van de duplicate detection
 
### Dataflow
 
```
Nieuwe afbeeldingen klaargezet voor integratie
        ↓
Laad bestaande hash-index (JSON)
        ↓
Per nieuwe afbeelding:
  ├── Bereken MD5 hash
  ├── MD5 al in index? → Exacte duplicate → overslaan + loggen
  ├── Bereken phash
  ├── Phash binnen threshold van bestaande? → Visuele duplicate → overslaan + loggen
  └── Geen match → uniek → toevoegen aan index
        ↓
Sla bijgewerkte hash-index op
        ↓
Log samenvatting: X nieuwe, Y duplicaten overgeslagen
```
 
### Module-structuur
 
| Bestand | Verantwoordelijkheid |
| --- | --- |
| `src/model/utils/duplicate_detector.py` | Hash-berekening, index laden/opslaan, duplicaten vinden |
| `tests/test_duplicate_detector.py` | 14 tests: MD5, phash, index I/O, find_duplicates, log_summary |
 
### Functies in `duplicate_detector.py`
 
| Functie | Wat het doet |
| --- | --- |
| `compute_md5(path)` | Berekent MD5 hash van file bytes |
| `compute_phash(path)` | Berekent perceptual hash van afbeeldingsinhoud |
| `load_hash_index(path)` | Laadt bestaande hashes uit JSON |
| `save_hash_index(index, path)` | Slaat hash-index op naar JSON |
| `find_duplicates(files, index)` | Checkt bestanden tegen index, returned uniek + duplicaten |
| `log_summary(unique, duplicates)` | Logt samenvatting van integratie |
 
## Realiseren: implementatie en resultaten
 
### Wat is er gebouwd
 
De duplicate detection module is volledig werkend geïmplementeerd in `src/model/utils/duplicate_detector.py`. De aanpak combineert MD5 (exact) en phash (visueel) hashing in één flow.
 
### Hoe de detectie werkt
 
1. Per afbeelding wordt eerst de MD5 hash berekend en vergeleken met de index.
2. Als de MD5 uniek is, wordt de phash berekend en vergeleken met alle bestaande phashes in de index via Hamming distance.
3. Als beide checks slagen, wordt het bestand als uniek gemarkeerd en worden de hashes aan de index toegevoegd.
4. Duplicaten worden gelogd met bestandsnaam, reden (exact of perceptual) en het bestand waarmee het matcht.
 
### Testresultaten
 
Alle 14 tests slagen in `test_duplicate_detector.py`
 
### Bug gevonden tijdens het testen
 
Bij de eerste testronde faalden twee tests: `test_no_duplicates_all_unique` en `test_index_grows_after_unique_files`. De oorzaak was dat de testafbeeldingen (egale kleuren zoals puur rood en puur groen) dezelfde perceptual hash opleveren. Phash kijkt naar structuur, niet kleur, en twee egale vlakken zijn structureel identiek.

De fix was om test-afbeeldingen te genereren met unieke pixelpatronen in plaats van egale kleuren. Dit is ook een relevante les voor de threshold-keuze: bij datasets met veel eenvoudige afbeeldingen kan de phash-threshold false positives opleveren.
 
## Bronnen
 
#### 1. imagehash documentatie
 
https://github.com/JohannesBuchner/imagehash
 
- imagehash biedt meerdere perceptual hashing algoritmen: average hash, perceptual hash (phash), difference hash, en wavelet hash.
- Phash is gebaseerd op de Discrete Cosine Transform (DCT) en is robuust tegen schaling, lichte kleurveranderingen en compressie-artefacten.
- De Hamming distance tussen twee hashes geeft aan hoe visueel verschillend twee afbeeldingen zijn: 0 = identiek, hoger = meer verschil.
- Relevant voor dit project: we gebruiken phash met een threshold van 5 om visueel identieke afbeeldingen te detecteren.
 
#### 2. Python hashlib — MD5
 
https://docs.python.org/3/library/hashlib.html
 
- hashlib biedt cryptografische hashfuncties waaronder MD5, SHA-1 en SHA-256.
- MD5 genereert een 128-bit hash en is geschikt voor het detecteren van exact identieke bestanden (file integrity check).
- Voor beveiliging is MD5 niet meer aanbevolen, maar voor duplicate detection is het prima — we willen geen cryptografische garanties, alleen snelle vergelijking.
- Relevant voor dit project: we gebruiken MD5 als eerste, snelle check voordat de duurdere phash wordt berekend.
 
#### 3. Pillow (PIL) documentatie
 
https://pillow.readthedocs.io/
 
- Pillow is de standaard Python library voor het openen, manipuleren en opslaan van afbeeldingen.
- `Image.open()` ondersteunt alle gangbare formaten (PNG, JPEG, BMP, etc.) en laadt de afbeelding lazy — pixels worden pas gelezen als ze nodig zijn.
- Relevant voor dit project: imagehash gebruikt Pillow intern om de afbeelding te laden voordat de hash wordt berekend.
 
#### 4. BoKSA AI Engineer - Adviseren
 
https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/advice/adviseren-ai-oplossing/
 
#### 5. BoKSA AI Engineer - Design principles
 
https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/design/design-principles/
 
## Beslissingen
 
| Beslissing | Keuze | Reden |
| -- | -- | -- |
| Hash-methode | MD5 + phash gecombineerd | MD5 is snel voor exact, phash vangt visuele duplicaten |
| Phash threshold | 5 (Hamming distance) | balans tussen detectie en false positives |
| Hash-index opslag | JSON | simpel, leesbaar, geen extra dependencies |
| Perceptual hash library | imagehash (phash) | bewezen, breed gebruikt, meerdere algoritmen beschikbaar |
| Index locatie | bij de dataset | hoort logisch bij de data, niet bij de code |