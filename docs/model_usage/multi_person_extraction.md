# Multi-Person en Person Extraction

## Waarom dit nodig is

### Betere trainingsdata

Een model leert het best van duidelijke voorbeelden.
Als meerdere personen in één crop zitten, leert het model sneller ruis dan patroon.

### Minder dubbele en onduidelijke samples

Bij live camera-input zie je vaak dezelfde persoon terug.
Met stabiele regels voorkom je dat die persoon onnodig vaak opnieuw wordt opgeslagen.

### Duidelijke verantwoordelijkheid in de code

De testfile opent alleen de camera en start de run.
De logica zit op één plek, waardoor gedrag makkelijker te begrijpen en te onderhouden is.

### Traceerbaarheid

Elke crop krijgt metadata zoals bron, tijdstip en bounding box.
Daardoor kun je altijd terugzien waar een sample vandaan komt.

## hoe het werkt

- Detecteer personen in een frame  
- Filter overlap en ongeldige detecties  
- Wacht tot een track stabiel genoeg is  
- Sla per persoon een crop op met metadata

## Waarom JSONL

- Makkelijk uitbreidbaar (append-only)
- Goed te gebruiken in data pipelines
- Simpel te verwerken in Python/pandas

## Waarom overlapvalidatie belangrijk is

### Betere datakwaliteit

Meer data is niet altijd betere data.
Als personen elkaar overlappen in één crop, verslechtert de kwaliteit van de trainingsset.

### Duidelijke labels

Bij overlap is minder duidelijk wie het doel object is.
Door die gevallen te filteren blijft de relatie tussen beeld en label logisch.

### Betere prestaties

Schonere input zorgt meestal voor betere generalisatie naar nieuwe situaties.

## Waarom minimale detectiegrootte belangrijk is

### Minder ruis uit verre personen

Hele kleine detecties zijn vaak ver weg, onscherp of gedeeltelijk in beeld. Als je die toch meeneemt, verslechtert de kwaliteit van de dataset.

### Betere focus op bruikbare voorbeelden

Door een minimale breedte en hoogte te gebruiken, hou je vooral de voorbeelden over waar kleding en vorm duidelijk zichtbaar zijn.

### Minder onnodige verwerking

Te kleine personen leveren vaak weinig goede informatie op. Door ze vroeg te filteren blijft de pipeline efficiënter.

### Consistente keuzes in het team

De minimale grootte staat in de configuratie, waardoor iedereen met dezelfde grenswaarden werkt. Dat maakt resultaten beter vergelijkbaar tussen runs.

## Waarom configuratie via YAML

### Herhaalbare resultaten

Met een config kun je dezelfde run op dezelfde manier opnieuw doen.

### Sneller experimenteren

Je kunt instellingen zoals confidence, timeout en stabiliteit aanpassen zonder code te wijzigen.

### Beter samenwerken

Iedereen gebruikt dezelfde instellingen, wat het gedrag voorspelbaar maakt.

## Waarom track-stabiliteit en timeout belangrijk zijn

### Minder spam-opslag

Zonder stabiliteit wordt te snel opgeslagen.
Zonder timeout kun je juist onnodig streng blijven voor oude tracks.

### Betere balans

Een redelijke timeout helpt om dezelfde persoon niet direct opnieuw als "nieuw" te behandelen.
Dat geeft rustiger en consistenter opslaggedrag.

## Waarom debugvisualisatie

### Snel zien wat er gebeurt

Met bounding boxes zie je direct of de filtering klopt.

### Begrijpbare beslissingen

Je ziet waarom iets wordt behouden of afgekeurd (KEEP/REJECT/WAIT/SEEN).

## Ontwerpkeuze

### Eerst betrouwbare dataflow

Eerst zorgen dat de output logisch en stabiel is.
Daarna pas verfijnen op snelheid en details.

### Iteratief verbeteren

Begin met duidelijke regels en stel daarna bij op basis van echte runs.
