# Risicoanalyse – Fashion Police AI Project (Design Phase)

## 1. Inleiding

Deze risicoanalyse richt zich op het Fashion Police AI-project in de ontwerpfase (design phase). Het doel is om vroegtijdig risico’s te identificeren en passende maatregelen te definiëren voordat het systeem wordt gebouwd.

Het systeem verwerkt beelddata van personen om gezichten te verwijderen, kleding te segmenteren en classificaties uit te voeren. Daarnaast wordt overwogen om het systeem live te gebruiken via een Raspberry Pi en datasets op te slaan in een private cloudomgeving, zoals Kaggle.

Door de combinatie van AI, beeldverwerking en live gebruik ontstaan risico’s op het gebied van privacy, beveiliging, betrouwbaarheid en ethiek.

---

## 2. Scope van de risicoanalyse

De risicoanalyse omvat de volledige datastroom van het systeem:

- Verzamelen van beelddata
- Opslaan van datasets (lokaal of cloud, zoals Kaggle)
- Pre-processing (face detection en removal)
- Model training (AI-modellen)
- Live gebruik (Raspberry Pi)
- Output en gebruik van resultaten
- Logging en monitoring

Buiten scope:
- Externe systemen die niet direct verbonden zijn met het project
- Niet-technische organisatorische processen

---

## 3. Systeemoverzicht (High-level)

Het systeem bestaat uit de volgende componenten:

1. Data input (afbeeldingen)
2. Dataset opslag (cloud/lokaal)
3. Pre-processing pipeline (face removal)
4. AI-modellen (classification & segmentation)
5. Inference (live verwerking via Raspberry Pi)
6. Output (labels en beelden)
7. Logging en monitoring

---

## 4. Identificatie van Assets

| Asset | Omschrijving | Belang |
|------|------|------|
| Ruwe beelddata | Originele afbeeldingen met gezichten | Zeer hoog (privacygevoelig) |
| Dataset | Verzamelde en opgeslagen data | Zeer hoog |
| Verwerkte beelden | Geanonimiseerde output | Hoog |
| AI-modellen | Getrainde modellen voor classificatie | Hoog |
| Labels | Resultaten van classificaties | Middel |
| Raspberry Pi device | Edge device voor live gebruik | Hoog |
| Opslagplatform (Kaggle) | Cloud opslag voor datasets | Zeer hoog |
| Logs | Rapportages en foutmeldingen | Middel |
| Codebase | AI pipeline en scripts | Hoog |

---

## 5. Dreigingen

| Dreiging | Beschrijving |
|------|------|
| Privacy schending | Gezichtsdata wordt niet correct verwijderd |
| Heridentificatie | Personen blijven herkenbaar |
| Bias in AI-model | Oneerlijke of scheve uitkomsten |
| Onjuiste classificatie | Verkeerde labels |
| Data leakage | Dataset wordt openbaar |
| Data manipulatie | Dataset wordt aangepast |
| Onveilig device | Raspberry Pi wordt aangevallen |
| Model misuse | Model wordt verkeerd gebruikt |
| Onvoldoende logging | Problemen blijven onzichtbaar |

---

## 6. Kwetsbaarheden

| Dreiging | Kwetsbaarheid |
|------|------|
| Privacy schending | Onnauwkeurige face detection |
| Heridentificatie | Overige kenmerken zichtbaar |
| Bias | Dataset niet representatief |
| Onjuiste classificatie | Slechte training/validatie |
| Data leakage | Verkeerde cloud instellingen |
| Data manipulatie | Geen dataset validatie |
| Onveilig device | Geen beveiliging op Raspberry Pi |
| Model misuse | Geen gebruiksrestricties |
| Logging issues | Geen monitoring |

---

## 7. Risicoanalyse per fase

### 7.1 Dataset fase

**Risico’s:**
- Onrechtmatig verzamelen van beelden
- Geen toestemming van personen
- Bias in dataset

---

### 7.2 Opslagfase

**Risico’s:**
- Dataset per ongeluk publiek (bijv. Kaggle)
- Onbevoegde toegang
- Geen encryptie

---

### 7.3 Pre-processing fase

**Risico’s:**
- Gezicht niet volledig verwijderd
- Privacy schending

---

### 7.4 Model training

**Risico’s:**
- Bias in model
- Onbetrouwbare output

---

### 7.5 Live gebruik (Raspberry Pi)

**Risico’s:**
- Onveilige configuratie
- Fysieke toegang
- Live verwerking zonder toestemming

---

### 7.6 Output gebruik

**Risico’s:**
- Verkeerde interpretatie van AI-output
- Discriminatie
- Misbruik van resultaten

---

## 8. Risicomatrix

| Risico | Fase | Kans | Impact | Risico |
|------|------|------|------|------|
| Privacy schending | Pre-processing | Midden | Hoog | Hoog |
| Dataset leak | Opslag | Laag/Midden | Hoog | Midden |
| Bias in model | Training | Hoog | Hoog | Hoog |
| Onveilige Raspberry Pi | Deployment | Midden | Hoog | Hoog |
| Onjuiste output | Inference | Midden | Midden | Midden |

---

## 9. Beheersmaatregelen (Design fase)

### Dataset
- Alleen data met toestemming gebruiken
- Direct anonimiseren (face removal bij input)
- Dataset documenteren

### Opslag
- Private opslag (bijv. Kaggle private)
- Toegangscontrole
- Encryptie

### Model
- Dataset balanceren
- Bias testen
- Model evalueren

### Raspberry Pi
- Device hardening
- Geen opslag van gevoelige data
- Alleen real-time verwerking

### Output
- Transparantie over modelgebruik
- Geen absolute interpretatie
- Onzekerheid aangeven

---

## 10. Security & Privacy principes

- Privacy by design
- Security by design
- Data minimalisatie
- Least privilege

---

## 11. Conclusie

De grootste risico’s binnen het Fashion Police project liggen in de verwerking van beelddata, met name rondom privacy en AI-betrouwbaarheid. Vooral het correct verwijderen van gezichten en het voorkomen van bias zijn cruciaal.

Daarnaast vormen datasetopslag en het gebruik van edge devices zoals een Raspberry Pi belangrijke risico’s. Door deze risico’s al in de ontwerpfase te adresseren kan het systeem veiliger en betrouwbaarder worden ontwikkeld.