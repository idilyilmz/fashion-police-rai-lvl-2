# Risicoanalyse in Cybersecurity

## 1. Inleiding

Risicoanalyse binnen cybersecurity is het systematisch identificeren, beoordelen en prioriteren van risico’s die impact kunnen hebben op systemen, data en processen. Het doel van risicoanalyse is niet alleen om kwetsbaarheden te vinden, maar om onderbouwde beslissingen te nemen over beveiligingsmaatregelen.

Een belangrijk inzicht is dat risico context-afhankelijk is en continu verandert. Daarom is risicoanalyse geen eenmalige activiteit, maar een doorlopend proces.

---

## 2. Kerncomponenten van Risicoanalyse

### 2.1 Asset Identification (Wat wil je beschermen?)

Assets zijn alle onderdelen die waarde hebben voor een organisatie. Dit kunnen zijn:

- Data (bijv. persoonsgegevens, logdata)
- Systemen (servers, databases, API’s)
- Processen (zoals login- of afsprakenfunctionaliteiten)

Voorbeeld:
- Patiëntgegevens → zeer hoge waarde (privacygevoelig, AVG)
- Logdata → gevoelig (bevat informatie over systeemgebruik en mogelijke aanvallen)

---

### 2.2 Threat Analysis (Wat kan er misgaan?)

Threats zijn potentiële gebeurtenissen die schade kunnen veroorzaken.

Voorbeelden van dreigingen:
- SQL injection
- Brute force attacks
- Insider threats
- Data leaks

Een veelgebruikte methode om threats te structureren is het STRIDE-model:
- Spoofing
- Tampering
- Repudiation
- Information Disclosure
- Denial of Service
- Elevation of Privilege

---

### 2.3 Vulnerability Analysis (Waarom kan het misgaan?)

Kwetsbaarheden zijn zwakke plekken in systemen die misbruikt kunnen worden.

Voorbeelden:
- Geen input validatie → SQL injection mogelijk
- Geen rate limiting → brute force mogelijk
- Slechte logging → aanvallen worden niet gedetecteerd

Belangrijk:
Een risico ontstaat pas wanneer een threat gebruik kan maken van een vulnerability.

---

### 2.4 Impact & Likelihood (Hoe erg en hoe waarschijnlijk?)

Bij risicoanalyse worden risico’s beoordeeld op:

- Likelihood (kans dat het gebeurt)
- Impact (gevolgen als het gebeurt)

Impact kan verder worden onderverdeeld in:
- Financieel
- Operationeel
- Reputatie
- Juridisch (bijv. AVG-boetes)

Voorbeeld:
- Data leak van patiëntgegevens  
  - Impact: zeer hoog  
  - Likelihood: medium  
  → Risico: hoog

---

## 3. Uitgebreidere Risicobeoordeling

Hoewel risico vaak wordt uitgedrukt als:

> Risico = kans × impact

is dit in de praktijk te simplistisch.

Andere belangrijke factoren zijn:

- Detectability (hoe snel wordt het ontdekt?)
- Exploitability (hoe makkelijk is het uit te voeren?)
- Exposure (hoe vaak komt het systeem in aanraking met de dreiging?)

Door deze factoren mee te nemen ontstaat een realistischer beeld van het risico.

---

## 4. Gebruik van Frameworks

Een gestructureerde risicoanalyse maakt gebruik van erkende frameworks.

Een belangrijk voorbeeld is:
- NIST (National Institute of Standards and Technology)
- NISTIR 8286A (integratie van cybersecurity risico in enterprise risk management)

Belangrijke principes:
- Risico’s koppelen aan business impact
- Niet alleen technische kwetsbaarheden analyseren
- Risico’s prioriteren op basis van organisatiedoelen

Een kwetsbaarheid is pas een risico wanneer deze impact heeft op de organisatie.

---

## 5. Continue Risicoanalyse

Risicoanalyse is een continu proces omdat:

- Nieuwe kwetsbaarheden ontstaan
- Systemen veranderen
- Aanvallers zich blijven ontwikkelen

Daarom zijn de volgende onderdelen essentieel:

- Monitoring
- Logging
- Periodieke heranalyse

---

## 6. Praktisch Voorbeeld

### Scenario: Login systeem

| Onderdeel      | Analyse                          |
|----------------|----------------------------------|
| Asset          | Gebruikersaccounts              |
| Threat         | Brute force attack              |
| Vulnerability  | Geen rate limiting              |
| Impact         | Account takeover                |
| Likelihood     | Hoog                            |
| Risico         | Hoog                            |

Dit voorbeeld laat zien hoe een abstract risico concreet wordt gemaakt.

---

## 7. Veelgemaakte Fouten

Veel risicoanalyses zijn onvoldoende diepgaand door:

- Te algemene beschrijvingen ("er is kans op hacking")
- Geen koppeling tussen threats en vulnerabilities
- Geen business impact meenemen
- Geen prioritering van risico’s
- Geen gebruik van frameworks

---

## 8. Conclusie

Een effectieve risicoanalyse combineert:

- Technische analyse (kwetsbaarheden en dreigingen)
- Organisatorische impact (business risico’s)
- Methodologische structuur (frameworks zoals NIST)

Door risico’s concreet te maken en te prioriteren kan een organisatie betere beveiligingsbeslissingen nemen en haar weerbaarheid verhogen.

## 9. Bronnen
https://www.toolshero.nl/besluitvorming/risicoanalyse/ 
https://www.cyberpilot.io/nl/cyberpilot-blog/hoe-doe-je-een-risicoanalyse-een-stapsgewijze-handleiding-gratis-template 
https://owasp.org
https://www.enisa.europa.eu
