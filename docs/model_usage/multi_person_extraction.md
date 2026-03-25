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

## Kort hoe het werkt

- Detecteer personen in een frame  
- Maak per persoon een crop  
- Sla elke crop apart op  
- Bewaar metadata per crop (JSONL)

## Waarom JSONL

- Makkelijk uitbreidbaar (append-only)
- Goed te gebruiken in data pipelines
- Simpel te verwerken in Python/pandas

## Waarom overlapvalidatie belangrijk is

### Betere datakwaliteit

Meer data is niet altijd beter.  
Als meerdere personen in één crop zitten, leert het model ruis in plaats van een duidelijk individu.

### Duidelijke labels

Bij meerdere personen is onduidelijk wie het label is.  
Door alleen single-person crops te gebruiken, blijft de relatie tussen beeld en label logisch.

### Betere prestaties

Schone data zorgt ervoor dat het model beter generaliseert naar nieuwe situaties.

## Waarom configuratie via YAML

### Herhaalbare resultaten

Met een config kun je dezelfde run altijd opnieuw uitvoeren.

### Minder fouten

Je voorkomt typefouten en inconsistenties uit lange command line commands.

### Beter samenwerken

Iedereen gebruikt dezelfde instellingen, wat het gedrag voorspelbaar maakt.

## Waarom debugvisualisatie

### Snel zien wat er gebeurt

Met bounding boxes zie je direct of de filtering klopt.

### Begrijpbare beslissingen

Je ziet waarom iets wordt behouden of afgekeurd (KEEP/REJECT).

## Ontwerpkeuze

### Eerst goede input

Slechte data = slecht model. Daarom eerst de input opschonen.

### Iteratief verbeteren

Begin simpel met duidelijke regels, en verfijn later waar nodig.
