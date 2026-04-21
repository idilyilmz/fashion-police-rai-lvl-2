# Modelvalidatie

Auteur: Idil Yilmaz

## 1. Aanleiding en context

## 2. Onderzoeksvraag en deelvragen

### 2.1 Hoofdvraag

*Hoe kan de kwaliteit van het DeepLabV3-model in het fashion-police project automatisch worden gevaliseerd in de GitLab CI/CD-pipeline*

### 2.2 Deelvragen

### Deelvraag 1 — Analyse van de huidige pipeline

*Welke GitLab CI-stages ontbreken in de huidige fashion-police pipeline voor het automatisch valideren van modelkwaliteit?*

### Deelvraag 2 — Keuze van de metric

*Welke segmentatiemetric sluit het best aan bij de negen kledingklassen van het fashion-police model?*

### Deelvraag 3 — Bepaling van de drempelwaarde

*Welke drempelwaarde voor de gekozen metric is realistisch als kwaliteitseis voor het DeepLabV3-model, gelet op vergelijkbare fashion-segmentatiedatasets?*

### Deelvraag 4 — Ontwerp van de CI-configuratie

*Hoe ziet een GitLab CI-configuratie eruit die de gekozen metric automatisch berekent en controleert tegen de vastgestelde drempelwaarde na een trainingsrun?*

### Deelvraag 5 — Realisatie en resultaat

*In hoeverre voldoet het DeepLabV3-model aan de vastgestelde drempelwaarde na implementatie van de validatiestap in de pipeline?*