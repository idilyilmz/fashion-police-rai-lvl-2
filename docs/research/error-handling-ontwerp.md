# Ontwerp: Foutafhandeling en Gebruikersfeedback

**Project:** Fashion Police  
**Auteur:** Idil Yilmaz  
**Sprint:** 4  
**Datum:** mei 2026  
**Gerelateerde issue:** #109

---

## 1. Aanleiding en context

De Fashion Police applicatie draait tijdens de conference demo op een Raspberry PI en wordt bediend door bezoekers zonder technische kennis.
De applicatie bestaat uit een FastAPI backend die een YOLO (yolo26l-seg) segmentatiemodel aanspreekt, en een HTML/JS frontend die via de `/predict` endpoint segmentatie-overlays ophaalt.

Bij het ontbreken van foutafhandeling leidt elke fout (zoals een niet-geladen model, een onbereikbare server, een kapotte camera) tot een stille crash of een technische stacktrace in de browser. 
Beide zijn onacceptabel tijdens een publieke demo.

Dit document beschrijft het ontwerp voor een gestructureerde foutafhandeling die zowel de backend als de frontend dekt.

---

## 2. Onderzoeksmethode en beroepstaken

### 2.1 Methode

Voor dit ontwerp is desk research uitgevoerd naar twee bronnen:

1. **RFC 9457** (IETF-standaard) — voor de technische structuur van HTTP error responses in REST APIs
2. **Nielsen Norman Group Usability Heuristics** — voor de UX-richtlijnen rondom het ontwerpen van foutmeldingen voor eindgebruikers

Daarnaast zijn de bestaande foutscenario's geïnventariseerd op basis van de architectuur van de Fashion Police applicatie (case study).

### 2.2 Deelvragen per beroepstaak (i-boksa AI Engineer)

Dit ontwerp raakt drie beroepstaken uit het HBO-i profiel AI Engineer:

**Analyseren**

1. Welke foutscenario's zijn er in de Fashion Police architectuur?
2. Welke standaarden bestaan er voor gestructureerde HTTP error responses in REST APIs?
3. Welke UX-richtlijnen zijn van toepassing op foutmeldingen voor niet-technische eindgebruikers?

**Adviseren / Ontwerpen**

4. Welke error response structuur is het meest geschikt voor de Fashion Police backend, gegeven de demo-context op een Jetson Orin?
5. Hoe worden foutmeldingen zo vormgegeven dat ze bruikbaar zijn voor bezoekers zonder technische kennis?

**Realiseren**

6. De implementatie van het ontwerp valt buiten de scope van dit document en wordt beschreven in issue #109.

---

## 3. Literatuuronderzoek

### 3.1 RFC 9457 — Problem Details for HTTP APIs

RFC 9457 (opvolger van RFC 7807, gepubliceerd door de IETF) definieert een gestandaardiseerd JSON-formaat voor foutresponses in HTTP APIs.
De standaard introduceert een "problem detail" object met vijf velden:

| Veld | Beschrijving |
|---|---|
| `type` | URI die het probleemtype identificeert |
| `title` | Leesbare samenvatting van het probleemtype |
| `status` | HTTP statuscode |
| `detail` | Leesbare uitleg van dit specifieke geval |
| `instance` | URI naar de exacte locatie van het probleem |

De standaard staat extensievelden expliciet toe. Het `detail`-veld is bedoeld om de client te helpen het probleem op te lossen, niet om debuginformatie te tonen (Nottingham & Wilde, 2016).

**Relevantie voor dit ontwerp:** 
RFC 9457 vormt de basis voor de keuze om gestructureerde JSON error responses te gebruiken in plaats van alleen een HTTP statuscode.

### 3.2 Nielsen Norman Group — Usability Heuristics

Nielsen Norman Group (2023) stelt in heuristiek #9:
*"Help Users Recognize, Diagnose, and Recover from Errors."*
Foutmeldingen dienen uitgedrukt te worden in gewone taal, moeten het
probleem én een oplossing communiceren, en moeten visueel opvallen
zodat gebruikers ze zeker zien.

Heuristiek #5 richt zich op foutpreventie: problemen dienen bij voorkeur
voorkomen te worden door foutgevoelige omstandigheden te elimineren,
of door de status te controleren vóór een actie wordt uitgevoerd.

**Relevantie voor dit ontwerp:**
- Heuristiek #9 → `user_message` veld in gewone taal, geen jargon
- Heuristiek #5 → `/health` endpoint die modelstatus controleert
  vóórdat een predict-call wordt gedaan

---

## 4. Foutscenario-inventarisatie

De volgende foutscenario's zijn geïdentificeerd op basis van de
Fashion Police architectuur:

| # | Scenario | Oorzaak | Waar het optreedt |
|---|---|---|---|
| 1 | Model niet geladen | `_model is None` bij opstart | Backend, `/predict` |
| 2 | Ongeldige afbeelding | Niet-ondersteund bestandstype of bestand groter dan 10 MB | Backend, `/predict` |
| 3 | Server onbereikbaar | FastAPI draait niet of netwerk weg | Frontend (fetch mislukt) |
| 4 | Camera niet beschikbaar | `/camera/start` geeft geen frames | Backend, `/camera/start` |

---

## 5. Ontwerpkeuzes

### 5.1 Gestructureerde JSON error response

**Gekozen structuur** (RFC 9457-geïnspireerd met extensieveld):

```json
{
  "type": "model_not_loaded",
  "status": 503,
  "detail": "Model is None at predict call",
  "user_message": "Het model is niet beschikbaar. Herstart de server."
}
```

**Onderbouwing:**
- `detail` bevat interne informatie, uitsluitend bestemd voor logging
- `user_message` is het extensieveld dat de frontend toont aan de gebruiker
- Scheiding van interne en externe informatie volgt RFC 9457: het
  `detail`-veld mag niet worden geparsed door clients voor weergave

**Alternatief overwogen:** alleen HTTP statuscode teruggeven.
**Afgewezen omdat:** de frontend niet kan differentiëren tussen
fouttypen zonder de body te parsen, wat leidt tot generieke meldingen
die de gebruiker niet helpen.

### 5.2 Foutmelding per scenario

| Scenario | HTTP status | `type` | `user_message` |
|---|---|---|---|
| Model niet geladen | 503 | `model_not_loaded` | "Het model is niet beschikbaar. Herstart de server." |
| Ongeldig bestandstype | 400 | `invalid_image` | "De afbeelding kon niet worden verwerkt." |
| Bestand te groot (>10 MB) | 413 | `file_too_large` | "Het bestand is te groot. Upload een afbeelding kleiner dan 10 MB." |
| Server onbereikbaar | — (NetworkError) | — | "Server niet bereikbaar. Controleer de verbinding." |
| Camera niet beschikbaar | 503 | `camera_unavailable` | "Camera niet beschikbaar. Controleer de aansluiting." |

**Onderbouwing taalgebruik:** conform Nielsen Norman heuristiek #9
zijn alle meldingen in gewone taal, zonder technische termen, en bevatten
ze waar mogelijk een herstelactie voor de gebruiker.

**Opmerking scenario 1:** De huidige `predict()` in
`src/model/segmentation/predictor.py` gooit een `RuntimeError` als
`_model is None`, maar de API handler in `src/backend/api/predict.py`
vangt dit momenteel niet op. Zonder implementatie resulteert dit in een
generieke 500 Internal Server Error. De afhandeling via `503 model_not_loaded`
is onderdeel van issue #109.

### 5.3 Foutpreventie via health check

Conform Nielsen Norman heuristiek #5 (foutpreventie) wordt het bestaande
`/health` endpoint uitgebreid met een modelstatuscheck. Het endpoint
retourneert momenteel uitsluitend `{"status": "ok"}` (`main.py`, regel 58).
Het ontwerp voegt hieraan een controle op `_model is None` toe, zodat een
niet-geladen model direct zichtbaar is bij het opstarten van de frontend —
zonder dat de gebruiker eerst een predict-call hoeft te doen.

### 5.4 Visuele weergave in de frontend

Foutmeldingen worden getoond in een banner direct boven de camera feed,
in een contrasterende kleur (rood/oranje achtergrond). Dit volgt
Nielsen Norman heuristiek #9: gebruik visuele opmaak die gebruikers
helpt foutmeldingen op te merken. De banner verdwijnt automatisch
zodra een volgende succesvolle response binnenkomt.

---

## 6. Conclusie

Het ontwerp voorziet in een gelaagde foutafhandeling:
- De **backend** retourneert gestructureerde JSON responses conform
  RFC 9457, met een scheiding tussen interne debuginformatie en de
  gebruikersboodschap
- De **frontend** toont gebruiksvriendelijke meldingen in gewone taal,
  conform Nielsen Norman heuristiek #9, en controleert proactief de
  serverstatus conform heuristiek #5

Vanuit de i-boksa beroepstaken bezien dekt dit document de
**analysefase** (foutscenario-inventarisatie, literatuuronderzoek) en de
**ontwerpfase** (error response structuur, user messages, health check,
visuele weergave). De **realisatiefase** wordt beschreven in issue #109.

---

## 7. Bronnen

- Nottingham, M., & Wilde, E. (2016). *Problem Details for HTTP APIs*
  (RFC 7807). IETF. https://datatracker.ietf.org/doc/html/rfc7807

- Wright, A., Andrews, H., Hutton, B., & Dennis, G. (2023). *Problem
  Details for HTTP APIs* (RFC 9457). IETF.
  https://www.rfc-editor.org/rfc/rfc9457.html

- Nielsen Norman Group. (2023). *Error-Message Guidelines*.
  https://www.nngroup.com/articles/error-message-guidelines/

- FastAPI. (z.d.). *Handling Errors*.
  https://fastapi.tiangolo.com/tutorial/handling-errors/
