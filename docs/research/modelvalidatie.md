# Modelvalidatie

Auteur: Idil Yilmaz

## 1. Aanleiding en context

## 1.1 Waarom dit onderwerp?

## 1.2 Context van het project

## 1.3 Huidige situatie van de CI/CD-pipeline

## 1.4 Probleemstelling

## 2. Onderzoeksvraag en deelvragen

### 2.1 Hoofdvraag

*Hoe kan de kwaliteit van segmentatiemodellen in het fashion-police project automatisch worden gevalideerd in de GitLab CI/CD-pipeline*

### 2.2 Deelvragen

De hoofdvraag wordt beantwoord in zes deelvragen. De eerste drie zijn
contextueel en leggen de begrippen uit de hoofdvraag vast. De laatste
drie zijn sturend en leiden tot een concreet advies, ontwerp en
implementatie. Samen dekken ze de vier BoKSA-leeruitkomsten voor AI
Engineer.

#### Deelvragen 1 t/m 3 — context en analyse

Deze deelvragen richten zich op het verkennen en analyseren van het
probleemgebied en sluiten aan bij de leeruitkomst **Analyseren**.

**Deelvraag 1.** Wat is het fashion-police project, en welke rol speelt
segmentatie binnen de applicatie?

**Deelvraag 2.** Wat zijn segmentatiemodellen, en hoe wordt de kwaliteit
ervan in de literatuur gemeten?

**Deelvraag 3.** Wat is een CI/CD-pipeline, hoe ziet de huidige
fashion-police pipeline eruit, en waarom is het automatisch valideren van
modelkwaliteit van belang?

#### Deelvraag 4 — advies

Deze deelvraag vertaalt de analyse naar een onderbouwde keuze en sluit
aan bij de leeruitkomst **Adviseren**.

**Deelvraag 4.** Welk segmentatiemodel, welke metric en welke
drempelwaarde sluiten het best aan bij de negen kledingklassen en de
dataset van het fashion-police project?

#### Deelvraag 5 — ontwerp

Deze deelvraag vertaalt het advies naar een concreet technisch ontwerp en
sluit aan bij de leeruitkomst **Ontwerpen**.

**Deelvraag 5.** Hoe ziet een uitbreiding van de GitLab CI/CD-pipeline
eruit die de gekozen metric na een trainingsrun automatisch berekent en
toetst aan de vastgestelde drempelwaarde?

#### Deelvraag 6 — realisatie

Deze deelvraag toetst het ontwerp in de praktijk en sluit aan bij de
leeruitkomst **Realiseren**.

**Deelvraag 6.** In hoeverre voldoet het huidige segmentatiemodel aan de
vastgestelde kwaliteitseis na implementatie van de validatiestap in de
pipeline?

## 2.3 Koppeling met BoKSA-leeruitkomsten

| Deelvraag | Leeruitkomst |
|-----------|--------------|
| 1, 2, 3   | Analyseren   |
| 4         | Adviseren    |
| 5         | Ontwerpen    |
| 6         | Realiseren   |

