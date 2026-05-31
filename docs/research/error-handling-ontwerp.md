# Ontwerp: Foutafhandeling en Gebruikersfeedback

**Project:** Fashion Police  
**Auteur:** Idil Yilmaz  
**Sprint:** 4  
**Datum:** mei 2026  
**Gerelateerde issue:** #109

## 1. Aanleiding en context

De Fashion Police applicatie heeft tijdens de conference demo op een Raspberry Pi gedraaid. 
De app wordt ook bediend door bezoekers zonder technische kennis. 
De applicatie bestaat uit een FastAPI backend die een YOLO segmentatiemodel aanspreekt, en een HTML/JS frontend die via de `/predict` endpoint segmentatie-overlays ophaalt.

Zonder foutafhandeling leidt elke fout, zoals een niet-geladen model, een onbereikbare server, een kapotte camera, tot een stille crash of een technische stacktrace in de browser. 
Beide zijn onacceptabel tijdens een publieke demo.

Dit document beschrijft het ontwerp voor een gestructureerde foutafhandeling die zowel de backend als de frontend dekt.

## 2. Onderzoeksmethode en beroepstaken

### 2.1 Methode

Voor dit ontwerp is desk research uitgevoerd naar twee bronnen:

1. **RFC 9457**. Voor de technische structuur van HTTP error responses in REST APIs
2. **Nielsen Norman Group Usability Heuristics**. Voor UX-richtlijnen rondom foutmeldingen voor eindgebruikers

Daarnaast zijn de bestaande foutscenario's geïnventariseerd op basis van de architectuur van de Fashion Police applicatie.

### 2.2 Deelvragen per beroepstaak

Dit ontwerp raakt drie beroepstaken uit het HBO-i profiel AI Engineer:

**Analyseren**

1. Welke foutscenario's zijn er in de Fashion Police architectuur?
2. Welke standaarden bestaan er voor gestructureerde HTTP error responses in REST APIs?
3. Welke UX-richtlijnen zijn van toepassing op foutmeldingen voor niet-technische eindgebruikers?

**Adviseren / Ontwerpen**

4. Welke error response structuur is het meest geschikt voor de Fashion Police backend, gegeven de demo-context?
5. Hoe worden foutmeldingen zo vormgegeven dat ze bruikbaar zijn voor bezoekers zonder technische kennis?

**Realiseren**

6. Welke aanpassingen zijn nodig in de bestaande codebase om het ontwerp te implementeren?

## 3. Literatuuronderzoek

### 3.1 RFC 9457 — Problem Details for HTTP APIs

RFC 9457 is de opvolger van RFC 7807 en definieert een gestandaardiseerd JSON-formaat voor foutresponses in HTTP APIs. 
De standaard introduceert een "problem detail" object met vijf velden:

| Veld | Beschrijving |
|---|---|
| `type` (string) | URI die het probleemtype identificeert |
| `title` (string) | Leesbare samenvatting van het probleemtype |
| `status` (number) | HTTP statuscode |
| `detail` (string) | Leesbare uitleg van dit specifieke geval |
| `instance` (string) | URI naar de exacte locatie van het probleem |

Extra velden zijn toegestaan.
Het `detail`-veld is bedoeld om de client te helpen het probleem te begrijpen, niet om debuginformatie te tonen (Wright et al., 2023). 
Dit is een belangrijk onderscheid, want je wil niet dat een eindgebruiker een interne foutspoor ziet.

### 3.2 Nielsen Norman Group — Usability Heuristics

Nielsen Norman Group (2023) stelt in heuristiek #9 dat foutmeldingen uitgedrukt moeten worden in gewone taal, het probleem én een oplossing moeten communiceren. 
Daarnaast moet het visueel opvallen zodat gebruikers ze niet missen.

Heuristiek #5 gaat over foutpreventie: problemen moet je bij voorkeur voorkomen door foutgevoelige omstandigheden te elimineren, of door de status te controleren vóór een actie wordt uitgevoerd.

Voor dit ontwerp betekent dit concreet: heuristiek #9 zorgt voor een `user_message` veld in gewone taal zonder moeilijke terminologie. 
Heuristiek #5 rechtvaardigt een `/health` endpoint dat de modelstatus controleert vóórdat een predict-call wordt gedaan.

## 4. Foutscenario-inventarisatie

Uit de analyse van de Fashion Police architectuur komen vier foutscenario's naar voren:

| # | Scenario | Oorzaak | Waar het optreedt |
|---|---|---|---|
| 1 | Model niet geladen | `_model is None` bij opstart | Backend, `/predict` |
| 2 | Ongeldige afbeelding | Niet-ondersteund bestandstype of bestand groter dan 10 MB | Backend, `/predict` |
| 3 | Server onbereikbaar | FastAPI draait niet of netwerk weg | Frontend (fetch mislukt) |
| 4 | Camera niet beschikbaar | `/camera/start` geeft geen frames | Backend, `/camera/start` |

## 5. Ontwerpkeuzes

### 5.1 Gestructureerde JSON error response

De gekozen structuur is geïnspireerd op RFC 9457, met een extra custom field:

```json
{
  "type": "model_not_loaded",
  "status": 503,
  "detail": "Model is None at predict call",
  "user_message": "Het model is niet beschikbaar. Herstart de server."
}
```

Het `detail`-veld bevat interne informatie, uitsluitend bestemd voor logging. 
Het `user_message` veld is wat de frontend toont aan de gebruiker. 
Dit onderscheid volgt RFC 9457: het `detail`-veld mag niet worden geparsed door clients voor weergave.

RFC 9457 schrijft ook een `title`-veld voor (leesbare samenvatting van het probleemtype). Dit veld is bewust weggelaten: in de Fashion Police context is de `type`-string (bv. `model_not_loaded`) al voldoende voor machine-leesbaarheid, en de `user_message` vervult de leesbare samenvatting voor de eindgebruiker. Een apart `title`-veld zou redundante informatie toevoegen zonder meerwaarde voor deze applicatie.

Een alternatief was om alleen een HTTP statuscode terug te geven. 
Dit is afgewezen omdat de frontend dan geen verschil kan tonen tussen fouttypen, wat leidt tot generieke meldingen die de gebruiker niet helpen.

### 5.2 Foutmelding per scenario

| Scenario | HTTP status | `type` | `user_message` |
|---|---|---|---|
| Model niet geladen | 503 | `model_not_loaded` | "Het model is niet beschikbaar. Herstart de server." |
| Ongeldig bestandstype | 400 | `invalid_image` | "De afbeelding kon niet worden verwerkt." |
| Bestand te groot (>10 MB) | 413 | `file_too_large` | "Het bestand is te groot. Upload een afbeelding kleiner dan 10 MB." |
| Server onbereikbaar | — (NetworkError) | — | "Server niet bereikbaar. Controleer de verbinding." |
| Camera niet beschikbaar | 503 | `camera_unavailable` | "Camera niet beschikbaar. Controleer de aansluiting." |

Alle meldingen zijn in gewone taal, zonder technische termen, en bevatten waar mogelijk een herstelactie. 
Dit sluit aan op heuristiek #9.

Wat betreft scenario 1: `predict()` in `src/model/segmentation/predictor.py` gooit een `RuntimeError` als `_model is None`.
De API handler in `src/backend/api/predict.py` vangt deze fout nu op en retourneert een `503 model_not_loaded` response met een Nederlandse `user_message`.

### 5.3 Foutpreventie via health check

Volgens heuristiek #5 is het bestaande `/health` endpoint uitgebreid met een modelstatuscheck (`main.py`). 
Het endpoint retourneert nu `{"status": "ok", "model_loaded": true}` als het model geladen is, of `{"status": "degraded", "model_loaded": false}` als dat niet het geval is.
Dit endpoint is direct te raadplegen voor monitoring of debuggen, en wordt ook aangeroepen vanuit het testscript (zie sectie 6.1).

### 5.4 Visuele weergave in de frontend

Foutmeldingen worden getoond in een banner direct boven de camera feed, in een contrasterende kleur (rood/oranje achtergrond). 
Dit sluit aan op heuristiek #9: visuele opmaak die gebruikers helpt foutmeldingen op te merken. 
De banner verdwijnt automatisch zodra een volgende succesvolle response binnenkomt.

### 5.5 Aanbeveling

Voor de huidige demo-context is de beschreven foutafhandeling afdoende. Voor een productieomgeving of een vervolgsprint wordt aanbevolen om foutmeldingen te loggen via een centrale logging-service, zodat fouten achteraf analyseerbaar zijn. Daarnaast verdient het `type`-veld uitbreiding naar een volledige URI conform de RFC 9457-specificatie, zodat de foutstructuur interoperabel is met andere systemen. Deze uitbreidingen zijn buiten scope voor Sprint 4 maar sluiten aan op de langetermijnarchitectuur van het project.

## 6. Realisatie

De implementatie is uitgevoerd in vier bestanden:

- `src/backend/api/predict.py`. Gestructureerde JSON error responses voor alle bekende fouttypen: `400 invalid_image` bij een niet-ondersteund bestandstype, `413 file_too_large` bij een bestand groter dan 10 MB, `422 image_processing_error` als de afbeelding niet gelezen kan worden (bv. corrupte PNG), en `503 model_not_loaded` als `predict()` een `RuntimeError` gooit. De try-block is gesplitst zodat pre-processing fouten en model-fouten afzonderlijk worden gerapporteerd.
- `src/backend/api/camera_stream.py`. Retourneert `503 camera_unavailable` als de camera niet opstart, en `400 stream_not_active` als `/camera/stop` wordt aangeroepen terwijl er geen actieve stream is. Beide responses gebruiken het consistente `type/status/detail/user_message`-patroon.
- `main.py`. Het `/health` endpoint retourneert nu `model_loaded: true/false`, zodat de frontend de modelstatus bij opstarten kan controleren zonder eerst een predict-call te doen.
- `src/frontend/classification-flow.js`. De frontend leest `user_message` uit de error response en toont dat in de banner. Bij het laden van de pagina wordt `/health` aangeroepen met een `AbortController`-timeout van 3 seconden, zodat een hangende server niet de UI blokkeert.

De werking is geverifieerd door handmatig alle foutscenario's te triggeren via curl en via geautomatiseerde integratietests (`tests/test_error_handling.py`).

### 6.1 Testscript

Om alle foutscenario's handmatig in één keer te testen is een bash-script toegevoegd: `test_errors.sh` in de projectroot. De `BASE_URL` is configureerbaar via een omgevingsvariabele (standaard `http://localhost:8000`), zodat het script ook op de Raspberry Pi of een andere host gebruikt kan worden.

Uitvoeren:

```bash
./test_errors.sh                          # lokaal
BASE_URL=http://192.168.1.42:8000 ./test_errors.sh  # Raspberry Pi
```

Het script test de volgende scenario's:

| Test | Verwacht resultaat |
|---|---|
| `GET /health` | `model_loaded: true`, status 200 |
| `POST /predict` met `text/plain` bestand | `type: invalid_image`, status 400 |
| `POST /predict` met bestand > 10 MB | `type: file_too_large`, status 413 |
| `GET /camera/status` | `is_streaming` en eventueel `last_error` |
| `POST /predict` met geldige afbeelding | `mask` en `overlay` in response, status 200 |

### 6.2 Geautomatiseerde integratietests

Naast het handmatige script zijn er 17 pytest-integratietests in `tests/test_error_handling.py`. Deze tests dekken alle foutscenario's uit sectie 4, inclusief de drie acceptatiecriteria (geen stacktrace, Nederlandse `user_message`, app blijft bereikbaar na fout).

```bash
python -m pytest tests/test_error_handling.py -v
```

## 7. Conclusie

Uit de foutscenario-inventarisatie komen vier risico's naar voren die relevant zijn voor de demo-context: een niet-geladen model, een ongeldige afbeelding, een onbereikbare server en een niet-beschikbare camera. 
RFC 9457 biedt een gestandaardiseerde structuur voor HTTP error responses, met een scheiding tussen debuginformatie (`detail`) en een leesbare toelichting. 
Nielsen Norman heuristieken #5 en #9 voegen daar twee eisen aan toe: foutmeldingen moeten in gewone taal zijn en een herstelactie bevatten, en problemen moeten bij voorkeur worden voorkomen vóórdat ze optreden.

De meest geschikte error response structuur voor Fashion Police is een RFC 9457-geïnspireerd JSON-object met een extra `user_message`-veld. 
Dit veld bevat een Nederlandse melding met herstelactie, zonder technische termen. 
De frontend toont uitsluitend dit veld. 
Foutpreventie wordt gerealiseerd via een uitgebreid `/health` endpoint dat de modelstatus controleert bij het opstarten van de applicatie.

De implementatie raakt vier bestanden: `predict.py`, `camera_stream.py`, `main.py` en `classification-flow.js`. 
Daarmee is het ontwerp volledig gerealiseerd binnen de bestaande codebase.

## 8. Bronnen

- Nottingham, M., & Wilde, E. (2016). *Problem Details for HTTP APIs* (RFC 7807). IETF. https://datatracker.ietf.org/doc/html/rfc7807

- Wright, A., Andrews, H., Hutton, B., & Dennis, G. (2023). *Problem Details for HTTP APIs* (RFC 9457). IETF. https://www.rfc-editor.org/rfc/rfc9457.html

- Nielsen Norman Group. (2023). *Error-Message Guidelines*. https://www.nngroup.com/articles/error-message-guidelines/

- FastAPI. (z.d.). *Handling Errors*. https://fastapi.tiangolo.com/tutorial/handling-errors/
