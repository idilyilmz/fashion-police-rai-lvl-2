# Learning Story: Duplicate Detection met Hashing

**Sprint**: 3

**Auteur**: Idil Yilmaz

**Gekoppelde user story**: Als gebruiker wil ik dat gedupliceerde afbeeldingen automatisch worden gedetecteerd en uitgesloten, zodat de dataset geen redundante data bevat.

## Beschrijving

In deze learning story onderzoek ik hoe afbeeldingsduplicaten betrouwbaar gedetecteerd kunnen worden in een dataset van kleding-segmentatie afbeeldingen. Ik kijk naar het verschil tussen exacte hashing (MD5) en perceptual hashing (phash), en wanneer welke aanpak geschikt is.

Daarnaast onderzoek ik hoe een hash-index efficiënt opgeslagen en bijgehouden kan worden naarmate de dataset groeit.

### Het doel

Een aanpak kiezen die betrouwbaar duplicaten detecteert en snel genoeg is voor gebruik op de Pi zonder het integratieproces significant te vertragen.

## Analyse: Waarom is duplicate detection nodig?

Bij het opbouwen van onze dataset komen afbeeldingen uit verschillende bronnen. Zonder controle kunnen dezelfde afbeeldingen meerdere keren in de dataset terechtkomen. Dit veroorzaakt problemen:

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

Onze dataset is (op het moment) klein genoeg dat JSON prima werkt. Het is makkelijk te debuggen (gewoon openen in een editor) en vereist geen extra dependencies. Als de dataset significant groeit, kan dit later naar SQLite gemigreerd worden.

### Library: imagehash vs eigen implementatie

|  | imagehash | eigen implementatie |
| -- | -- | -- |
| Betrouwbaarheid | bewezen, breed gebruikt | risico op fouten |
| Onderhoud | community-maintained | zelf onderhouden |
| Features | phash, ahash, dhash, whash | alleen wat je zelf bouwt |
| Dependencies | Pillow, numpy, pywavelets | alleen Pillow |

### Keuze: imagehash.

Het is een gevestigde library met meerdere hash-algoritmen. Phash is het meest geschikt voor onze use case omdat het robuust is tegen kleine visuele veranderingen.
