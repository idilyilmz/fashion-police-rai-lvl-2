# Multi-Person Frame Splitting

## Waarom dit nodig is

### Betere trainingsdata

Een model moet leren van duidelijke voorbeelden.
Als meerdere personen in één sample zitten, leert het model ruis in plaats van een individu.

### Minder verwarring in labels

Bij meerdere personen is het vaak onduidelijk op wie het label slaat.
Door per persoon te werken, heeft elk sample één duidelijke target.

### Consistente en reproduceerbare dataset

Elke crop krijgt een unieke, herleidbare ID.
Daardoor kun je experimenten opnieuw uitvoeren en resultaten vergelijken.

### Traceerbaarheid

Bij elke crop wordt metadata opgeslagen (bron, tijdstip en bounding box).
Hiermee kun je altijd terugzien waar een sample vandaan komt en hoe het is gemaakt.

### Voorbereid op uitbreiding

De structuur ondersteunt nu al tracking en video.
Daardoor hoef je later niets opnieuw op te bouwen.

## Kort hoe het werkt

- Detecteer personen in een frame  
- Maak per persoon een crop  
- Sla elke crop apart op  
- Bewaar metadata per crop (JSONL)

## Waarom JSONL

- Makkelijk uitbreidbaar (append-only)
- Goed te gebruiken in data pipelines
- Simpel te verwerken in Python/pandas
