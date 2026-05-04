## Adviesmatrix — ontwerpkeuzes en onderbouwing

Kort overzicht: dit bestand verzamelt per geïdentificeerd risico de mogelijke opties, de gekozen maatregel en de reden daarvan. Het dient als uitvoerbare checklist voor implementatie en review.

### Samenvatting keuzes

- Kernprincipe: dataminimalisatie + anonimisering als eerste verdedigingslinie.
- Presentatie: modeluitkomsten altijd als "inschatting" met toelichting en onzekerheidsindicatie.
- Bewaarbeleid: bronbeelden zoveel mogelijk niet bewaren; afgeleide kenmerken kort bewaren (standaard: 7 dagen prototype).

---

### Matrix (Risico → Opties → Gekozen maatregel → Reden → Impact / status)

| Risico | Opties | Gekozen maatregel | Reden | Impact / Status |
|---|---|---|---|---|
| Herkenbaarheid (herleidbare gezichten) | 1) Geen maatregel (snelste prototyping) 2) Face blur 3) Crop op kledinggebied 4) Verwerking lokaal en verwijder bron | 2 + 3 (Face blur + crop kleding), en waar mogelijk 4 | Combinatie geeft beste balans privacy/bruikbaarheid: kledingdata blijft, gezichten worden moeilijk herkenbaar | Hoog — Implementatie: POC anonimisering |
| Bias / oneerlijke uitkomsten | 1) Geen actie 2) Dataset augmentatie / reweight 3) Evaluatie per subgroep en model‑retrain | 3 eerst: meet en rapporteer per subgroep; daarna 2 indien nodig | Meetbaarheid eerst, technische mitigatie op basis van cijfers | Middel — Testplan vereist |
| Onjuiste interpretatie door gebruiker | 1) Presentatie als feit 2) Presentatie als inschatting + uitleg 3) Menselijke review‑stap | 2 + 3: toon onzekerheid, korte toelichting en optionele menselijke review bij gevoelige voorspellingen | Verlaagt kans op misbruik en verkeerde beslissingen | Middel — UI wijziging nodig |
| Data‑opslag & bewaartermijn | 1) Onbeperkt opslaan 2) Korte bewaartermijn + verwijdering 3) Alleen afgeleide kenmerken bewaren | 2 + 3: bewaar alleen afgeleide kenmerken; verwijder bronbeelden direct of binnen 24 uur (prototype default: 7 dagen) | Minimaliseert risico bij datalek | Middel — Policy en script nodig |
| API beveiliging / brute force | 1) Geen rate limiting 2) Rate limiting & logging 3) Auth + sterke wachtwoorden | 2 + 3: rate limiting op endpoints, eenvoudige auth (prototype), logs zonder gevoelige data | Beschermt tegen misbruik en opschaling van aanvallen | Middel — Configuratie nodig |

---

### Technische specificaties (kort)

- Anonimisering: face blur met OpenCV + crop op kleding bounding box (yolo/person segmentatie). 
- Bewaartermijnen: afgeleide kenmerken: 7 dagen standaard; review na feedback. Bronbeelden: direct verwijderen na verwerking, of maximaal 24 uur als noodzakelijk.
- Logging: alleen operationele events (timestamp, action, non‑sensitive id); geen afbeeldingen of herkenbare metadata in logs.
- Toegang: simpele role‑based toegang (ontwikkelaar / reviewer). Gebruik filesystem perms in prototype.

### Acceptatiecriteria (voor docent/TA)

- Geen herkenbare gezichten in opgeslagen dataset (visuele steekproef of hash‑check).
- Bias‑rapport aanwezig: per‑groep F1/accuracy en geen >15% verschil
- Bewaartermijn wordt technisch afgedwongen (cron job of cleanup script).
- Uitleg zichtbaar in UI bij elke voorspelling; menselijke review mogelijk.

### Implementatie‑taken (kort) — prioriteit

1. Maak POC‑anonimiseringsscript (prio: hoog)
2. Voeg cleanup script toe voor automatische verwijdering na 7 dagen (prio: middel)
3. Schrijf bias‑test script: per‑subgroep metrics en eenvoudige rapportage (prio: middel)
4. Pas UI aan: toon onzekerheid en korte toelichting bij resultaat; knop voor 'Request human review' (prio: middel)

---


### Aanbeveling

Kies voor een beeldgerichte aanpak: vervaag of verwijder gezichten, analyseer alleen relevante kledingdelen, en presenteer resultaten als inschatting met korte toelichting. Dat is technisch haalbaar en sluit aan bij verantwoorde toepassing.

### Kort advies voor de bouw

- Voeg een face‑blur stap toe in de upload/processing flow.
- Implementeer automatische crop of segmentatie voor kleding.
- Maak een resultaatscherm met uitleg en onzekerheid.
- Toon een preview van het bewerkte beeld naast het origineel.
- Documenteer de pipeline: beeld → bewerking → model → resultaat.
