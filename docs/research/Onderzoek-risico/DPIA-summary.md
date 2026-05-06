# DPIA-summary: Fashion Police Applicatie

## 1. Overzicht van de verwerking

### Wat doet de app?
De Fashion Police applicatie analyseert beelden van personen om kledingkenmerken te herkennen en een mogelijke studie- of beroepsrichting in te schatten.

### Wat voor data verwerkt het?
- **Primaire data**: Beelden van personen (foto's of camerafeeds)
- **Afgeleide data**: Gedetecteerde kledingkenmerken
- **Output-data**: Classificatieresultaten (voorspelde beroepsrichting)
- **Technische data**: Logs van verwerkingsstappen

### Welke betrokkenen zijn er?
- **Eindgebruikers**: personen die foto's uploaden
- **Proefpersonen**: deelnemers in tests
- **Projectteam**: Mensen die resultaten en logs kunnen zien

---

## 2. Risico-inventaris

### Hoge risico's

| Risico | Beschrijving | Impact | Waarschijnlijkheid |
|---|---|---|---|
| Herkenbare gezichten in opslag | Beelden met herkenbare gezichten kunnen uitlekken | Hoog (privacy-inbreuk) | Gemiddeld |
| Ongeautoriseerde toegang | Iemand zonder toestemming beelden of resultaten inzien | Hoog (vertrouwensbreuk) | Laag (klein project) |
| Bias in classificatie | Model discrimineert bepaalde groepen | Gemiddeld (reputatie + ethiek) | Gemiddeld |
| Verkeerde interpretatie | Gebruiker neemt uitkomst te serieus | Gemiddeld (misuse) | Hoog |

### Gemiddelde risico's

| Risico | Beschrijving | Impact | Waarschijnlijkheid |
|---|---|---|---|
| Langdurige bewaring | Beelden langer opgeslagen dan nodig | Laag-Gemiddeld (data hoarding) | Gemiddeld |
| Onnauwkeurige logs | Logs bevatten gevoelige informatie | Laag (kan uitlukken) | Laag |
| Datalekken in transit | Beelden niet veilig verzonden | Gemiddeld | Laag |

---

## 3. Geplande mitigaties

### Technische maatregelen

| Risico | Maatregel | Implementatie |
|---|---|---|
| Herkenbare gezichten | Face blur voordat opslag; crop op kledingdeel | Preprocessing in backend |
| Ongeautoriseerde toegang | Beperkte toegangscontrole; logging van acties | Auth-layer + audit logs (zonder gezichten) |
| Langdurige bewaring | Automatische verwijdering na 7-30 dagen | Cleanup-taak in backend |
| Datalekken | HTTPS/TLS voor transport | Standard deployment |

### UI/UX maatregelen

| Risico | Maatregel | Implementatie |
|---|---|---|
| Verkeerde interpretatie | Resultaat tonen als "inschatting", niet als feit | Duidelijke taal + uitleg op scherm |
| Bias-gevoeligheid | Waarschuwing over model-beperkingen | Footer/disclaimer op resultaatpagina |

### Organisatorische maatregelen

| Risico | Maatregel | Implementatie |
|---|---|---|
| Bias in classificatie | Testen op verschillende groepen; bijzonder attent op geslacht, huidskleur, leeftijd | Validation-fase voor elke versie |
| Datalekken door menselijke fout | Minimale menselijke toegang tot beelden | Alleen logs, geen direct beeld-inzage |

---

## 4. Privacy-impactbeoordeling per asset

### Beelden (foto's/videofeeds)
- **Gevoeligheid**: Zeer hoog (kunnen mensen identificeren)
- **Hoeveelheid**: Beperkt (alleen testfase)
- **Bewaarperiode**: Kort (7-30 dagen na verwerking)
- **Mitigation**: Face blur + crop; automatische verwijdering
- **Restrisico**: Laag

### Kledingkenmerken (afgeleide data)
- **Gevoeligheid**: Laag-Gemiddeld (geen direct identificatie)
- **Hoeveelheid**: Gemiddeld (per foto 1 set kenmerken)
- **Bewaarperiode**: Kort tot gemiddeld
- **Mitigation**: Gekoppeld aan geanonimiseerde afbeelding
- **Restrisico**: Laag

### Classificatieresultaten
- **Gevoeligheid**: Laag (slechts inschattingen, geen harde waarheid)
- **Hoeveelheid**: Klein
- **Bewaarperiode**: Per test bepaald
- **Mitigation**: Tonen als "inschatting"; logs minimaal
- **Restrisico**: Zeer laag

---

## 5. Wettelijke/ethische grondslag

### AVG-compliancy
- **Rechtmatige grondslag**: Toestemming + gerechtvaardig belang (onderwijsonderzoek)
- **Doelbinding**: Alleen voor kledinganalyse
- **Dataminimalisatie**: Alleen kledinggebied verwerken via crop/blur
- **Recht op vergetelheid**: Automatische verwijdering na termijn
- **Transparantie**: Gebruiker ziet welke stappen gebeuren (preview)

### Ethische overwegingen
- **Fairness**: Testen op bias; waarschuwing over beperkingen
- **Accountability**: Demo-modus toont gehele proces
- **Transparency**: Resultaat niet als "hard oordeel" gepresenteerd

---

## 6. Restrisico's en aanbevelingen

### Restrisico's na mitigatie

| Risico | Niveau | Toelichting |
|---|---|---|
| Herkenbare gezichten | Laag | Face blur + crop; beelden niet lang opgeslagen |
| Bias in classificatie | Gemiddeld | Model kan nog steeds vooroordelen hebben; regelmatig testen nodig |
| Misinterpretatie door gebruiker | Gemiddeld | Inschatting duidelijk gemaakt, maar gebruiker kan toch verkeerd begrijpen |
| Ongeautoriseerde toegang | Zeer laag | Klein project; beperkte toegang; logging |

### Aanbevelingen

1. **Voor gebruik**: 
   - Testgebruikers schriftelijk informeren over wat het systeem doet en niet doet
   - Duidelijk maken dat voorspellingen niet bindend zijn
   
2. **Voor toekomstige versies**:
   - Bias-testing uitbreiden naar meer groepen
   - Logging verbeteren zonder gevoelige data
   - Gebruiker-feedback over interpretatie verzamelen

3. **Voor documentatie**:
   - Deze DPIA regelmatig herzien na updates
   - Test-resultaten documenteren voor audit

---

## 7. Conclusie

De Fashion Police applicatie kan onder de geplande mitigaties **verantwoord** worden gebruikt voor onderwijsonderzoek. 

De belangrijkste beschermingsmaatregelen zijn:
- Face blur + automatische crop → beperkt privacy-risico op beelden
- Korte bewaartermijn → minder kans op datalekken
- Duidelijke presentatie van resultaten → beperkt misinterpretatie
- Periodieke bias-testing → ethisch verantwoord

**Voorwaarden**: 
- Gebruikers moeten toestemming geven
- Projectteam moet zich houden aan bewaartermijnen
- Regelmatig testen op bias en onverwachte effecten

