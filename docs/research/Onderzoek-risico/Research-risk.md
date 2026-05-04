


## Titel
**Risicoanalyse en privacy‑impact van de Fashion Police‑applicatie**

## Aanleiding
De Fashion Police‑app verwerkt beelden van personen en gebruikt ML‑modellen om kledingitems te analyseren en classificaties te geven. Omdat dit type gegevens privacyrisico's, bias en mogelijke misinterpretatie kan veroorzaken, is een systematische risicoanalyse en ontwerpbeoordeling nodig voordat we opschalen naar een pilot of publiek gebruik. Dit document identificeert risico's en geeft aanbevelingen voor privacy‑gedreven ontwerpkeuzes.

## Context
Het onderzoek vindt plaats binnen de projectgroep en behandelt een prototype webapplicatie met bijbehorende backend(s) en dataset.

- Organisatie: studentproject / onderzoeksgroep
- Frontend: HTML, CSS (eventueel met lichte JavaScript), statische of server‑rendered pagina's
- Backend: Python (Flask/Django/ML‑pipelines) en/of Java (Spring) services voor API en verwerking
- Gebruikers: proefpersonen en eindgebruikers die foto’s uploaden of camera‑feeds gebruiken
- Technische omgeving: opslag van afbeeldingen (object storage of filesystem), Python‑gebaseerde ML‑scripts/servers, Java‑services voor schaal en dataset management

## Probleemstelling
De app verwerkt (mogelijke) persoonsgegevens en genereert automatische classificaties. Dit leidt tot risico's rond privacy (identificeerbaarheid, bewaartermijnen), ethiek (bias en discriminatie), en veiligheid (toegangscontrole, datalekken). Het is onduidelijk welke mitigaties benodigd zijn om acceptabel en verantwoord gebruik mogelijk te maken.

## Doel van het onderzoek
Het doel is om:
- Een overzicht te maken van privacy‑, ethische en technische risico’s.
- Praktische mitigaties en ontwerpaanbevelingen voor te stellen (privacy by design, security hardening, dataset governance).
- Te bepalen of en onder welke voorwaarden een gecontroleerde pilot verantwoord kan plaatsvinden.

## Hoofdvraag
Hoe kan de Fashion Police-applicatie verantwoord worden ontworpen?


## Deelvraag 1
Wat is de context, het doel en de werking van de Fashion Police-applicatie?

### Inleiding
Om te bepalen hoe de Fashion Police-applicatie verantwoord ontworpen kan worden, is het eerst nodig om duidelijk te maken wat de applicatie precies inhoudt. In deze deelvraag wordt daarom beschreven binnen welke context het project plaatsvindt, wat het doel van de applicatie is en hoe de applicatie op hoofdlijnen werkt.

### Context
Fashion Police is een AI-project dat wordt ontwikkeld binnen een onderwijscontext. Het project richt zich op het analyseren van beelden van personen, waarbij de nadruk ligt op kledingkenmerken. Op basis van deze kenmerken probeert de applicatie een voorspelling te doen over een mogelijke studie- of beroepsrichting van een persoon.

De context van dit project is technisch, maatschappelijk en ethisch. Technisch gezien gaat het om een AI-toepassing die werkt met beeldverwerking, datasets en classificatiemodellen. Maatschappelijk en ethisch gezien is het project relevant omdat beelden van personen worden gebruikt en omdat de applicatie uitspraken doet over mensen op basis van uiterlijke kenmerken. Daardoor spelen ook privacy, betrouwbaarheid en verantwoordelijkheid een belangrijke rol.

Daarnaast bevindt het project zich in een ontwikkel- en ontwerpfase. Dit betekent dat niet alleen wordt gekeken naar wat de applicatie moet kunnen, maar ook naar de manier waarop deze op een verantwoorde wijze ontworpen en ingericht kan worden.

### Doel
Het doel van de Fashion Police-applicatie is om op basis van kledingkenmerken in beelden een inschatting te maken van een mogelijke studie- of beroepsrichting. Het project dient als verkenning van wat AI kan betekenen binnen beeldanalyse en classificatie.

Daarbij is het niet alleen belangrijk dat de applicatie technisch functioneert, maar ook dat wordt onderzocht onder welke voorwaarden dit op een verantwoorde manier kan gebeuren. Het doel is daarom tweeledig: enerzijds het ontwikkelen van een werkende AI-toepassing, en anderzijds het onderbouwen hoe deze toepassing veilig, verantwoord en bewust ontworpen kan worden.

### Werking
De werking van de Fashion Police-applicatie bestaat op hoofdlijnen uit meerdere stappen. Eerst worden beelden van personen verzameld of ingevoerd. Vervolgens worden deze beelden verwerkt, waarbij de focus ligt op zichtbare kledingkenmerken. Deze kenmerken worden daarna gebruikt als input voor een AI-model dat een classificatie of voorspelling maakt.

De globale werking kan als volgt worden beschreven:

1. Een afbeelding of camerabeeld van een persoon wordt aangeleverd.
2. Het systeem verwerkt het beeld en richt zich op de relevante visuele kenmerken van kleding.
3. Deze kenmerken worden gebruikt door een model dat patronen herkent.
4. Het model geeft als output een voorspelling van een mogelijke studie- of beroepsrichting.
5. Deze output kan vervolgens worden getoond, geanalyseerd of verder beoordeeld.

Afhankelijk van de uiteindelijke technische uitwerking kan dit proces lokaal of binnen een afgeschermde omgeving plaatsvinden. Ook kunnen extra stappen worden toegevoegd, zoals gezichtsverwijdering, segmentatie of filtering, om de verwerking gerichter en privacyvriendelijker te maken.

### Conclusie
De Fashion Police-applicatie is een AI-project binnen een onderwijscontext waarin beelden van personen worden geanalyseerd op basis van kledingkenmerken. Het doel van de applicatie is om een mogelijke studie- of beroepsrichting te voorspellen, terwijl tegelijkertijd wordt onderzocht hoe dit op een verantwoorde manier kan worden ontworpen. De werking bestaat uit beeldinvoer, verwerking van kledingkenmerken en classificatie via een AI-model. Deze context vormt de basis voor het verdere onderzoek naar verantwoord ontwerpen.

## Deelvraag 2
Welke criteria uit de eerder gemaakte risicoanalyse laten zien of de Fashion Police-applicatie verantwoord genoeg is voor de pilot?

### Inleiding
Bij deze deelvraag gebruiken we de risicoanalyse die al eerder is gemaakt als basis. We kijken niet meer alleen naar een algemene uitleg van verantwoord ontwerpen, maar vooral naar wat dat concreet betekent voor deze app en deze pilot.

### Criteria
Een applicatie kan als verantwoord worden gezien als aan een aantal basisvoorwaarden is voldaan:

- **Doelbinding:** de applicatie gebruikt gegevens alleen voor het afgesproken doel.
- **Dataminimalisatie:** er wordt niet meer data verwerkt dan echt nodig is.
- **Privacy en toestemming:** gebruikers moeten weten welke data wordt gebruikt en waarom.
- **Veiligheid:** gegevens moeten goed beschermd zijn tegen misbruik of datalekken.
- **Transparantie:** het moet duidelijk zijn hoe de applicatie tot een uitkomst komt.
- **Eerlijkheid:** het systeem mag geen onnodige vooroordelen of oneerlijke uitkomsten geven.
- **Menselijke controle:** er moet ruimte zijn om uitkomsten te bekijken, te beoordelen of te corrigeren.
- **Betrouwbaarheid:** de applicatie moet logisch, stabiel en controleerbaar werken.

### Toepassing op het project
Voor Fashion Police betekent dit dat we per risico uit de analyse kijken wat er in de praktijk moet kloppen. Denk aan beeldverwerking, opslag, toegang, uitleg van de output en het zo klein mogelijk houden van gevoelige data. We willen dus weten of de app in de pilot echt verantwoord gebruikt kan worden, niet alleen of dat in theorie zo klinkt.

Daarnaast is het belangrijk dat het systeem uitlegbaar blijft. Een gebruiker of onderzoeker moet globaal kunnen begrijpen op basis van welke kenmerken de applicatie een voorspelling maakt. Als dat niet duidelijk is, wordt het lastiger om het systeem verantwoord te noemen.

### Conclusie
Verantwoord ontwerpen binnen het Fashion Police-project betekent hier dat de app op de punten uit de risicoanalyse goed genoeg scoort om in een pilot te gebruiken. De nadruk ligt dus op de echte toepassing: data, veiligheid, uitleg, controle en betrouwbaarheid in deze concrete app.
**Methode:** literatuuronderzoek, analyse van richtlijnen en theorie, koppeling met de eerder gemaakte risicoanalyse

## Deelvraag 3
Welke risico’s uit de eerder gemaakte analyse zijn het belangrijkst voor de Fashion Police-pilot en hoe werken die door in het ontwerp?

### Inleiding
In deze deelvraag gebruiken we de risicoanalyse die al is gemaakt als vertrekpunt. We gaan dus niet opnieuw helemaal vanaf nul, maar vertalen de gevonden risico’s naar de echte app en de pilot.

### Belangrijkste risico’s
De belangrijkste risico’s binnen dit project zijn:

- **Privacyrisico’s:** beelden kunnen personen herkenbaar maken, ook als dat niet de bedoeling is.
- **Bias en oneerlijke uitkomsten:** het model kan onbedoeld vooroordelen versterken of bepaalde groepen anders behandelen.
- **Onjuiste interpretatie:** gebruikers kunnen de output te serieus nemen of verkeerd begrijpen.
- **Veiligheidsrisico’s:** opgeslagen beelden of modeldata kunnen verkeerd gebruikt of gelekt worden.
- **Te veel data verzamelen:** het systeem kan meer informatie opslaan dan nodig is voor de opdracht.
- **Gebrek aan transparantie:** als niet duidelijk is hoe de applicatie werkt, wordt het lastiger om haar goed te beoordelen.

### Aandachtspunten voor het ontwerp
Om deze risico’s te verkleinen, moet het ontwerp op een paar dingen letten:

- Alleen gegevens gebruiken die echt nodig zijn voor de functie van de app.
- Beelden zo verwerken dat gevoelige onderdelen, zoals gezichten, zo min mogelijk centraal staan.
- Duidelijk maken dat de uitkomst een inschatting is en geen vaststaand oordeel.
- Goed nadenken over opslag, toegang en verwijdering van data.
- Het systeem testbaar en controleerbaar houden, zodat fouten sneller zichtbaar worden.
- Bij voorkeur een mens laten meekijken bij belangrijke uitkomsten of beslissingen.

### Toepassing op het project
Voor Fashion Police betekent dit dat we de belangrijkste risico’s uit de eerdere analyse koppelen aan concrete onderdelen van de app. Bijvoorbeeld: waar gaat beelddata heen, wie kan erbij, hoe voorkomen we dat gezichten of andere gevoelige delen onnodig worden gebruikt, en hoe voorkomen we dat de output te stellig wordt gepresenteerd. Zo maken we de risicoanalyse direct bruikbaar voor het ontwerp.

### Conclusie
De grootste aandachtspunten in het ontwerp van Fashion Police zijn de risico’s die al eerder zijn gevonden, maar nu vertaald naar de echte app en pilot. Door die risico’s direct mee te nemen in het ontwerp, maken we de stap van analyse naar toepassing.
**Methode:** risicoanalyse, threat modelling, literatuuronderzoek, koppeling met de eerdere analyse

## Deelvraag 4
Welke ontwerpkeuzes en maatregelen lossen de belangrijkste risico’s uit de analyse op en maken de Fashion Police-applicatie beter voor de pilot?

### Inleiding
In deze deelvraag werken we de risicoanalyse echt uit naar ontwerpkeuzes. We kijken dus niet alleen naar wat er theoretisch kan, maar naar wat we in deze app moeten bouwen of aanpassen om de risico’s kleiner te maken.

### Ontwerpkeuzes
Voor een verantwoord ontwerp zijn vooral deze keuzes belangrijk:

- **Beperk de dataverwerking:** gebruik alleen de data die echt nodig is voor de functie van de applicatie.
- **Maak privacy zichtbaar in het ontwerp:** laat duidelijk zien welke data wordt gebruikt en waarom.
- **Verwerk beelden veilig:** sla beelden zo kort mogelijk op en scherm gevoelige onderdelen af waar dat kan.
- **Maak de output voorzichtig:** presenteer uitkomsten als inschatting, niet als harde waarheid.
- **Zorg voor controle:** laat een gebruiker of onderzoeker de uitkomst kunnen bekijken, aanpassen of afkeuren.
- **Houd het systeem uitlegbaar:** maak het duidelijk op basis van welke kenmerken het model werkt.

### Maatregelen
Naast ontwerpkeuzes zijn er ook praktische maatregelen nodig:

- Instellen van duidelijke bewaartermijnen voor afbeeldingen en resultaten.
- Toegangscontrole voor bestanden, modellen en API’s.
- Logging van belangrijke acties zonder gevoelige data onnodig op te slaan.
- Testen op bias, foutgevoeligheid en onverwachte uitkomsten.
- Mogelijkheid om data en resultaten weer te verwijderen.
- Duidelijke waarschuwingen of uitleg voor gebruikers over de beperkingen van het systeem.

### Toepassing op het project
Voor Fashion Police betekent dit dat we de app zo inrichten dat de grootste risico’s uit de analyse minder kans krijgen. Dus: minder data bewaren, veilige toegang regelen, duidelijk maken wat de output wel en niet betekent, en zorgen dat de app nog controleerbaar blijft. Zo wordt de ontwerpvraag direct gekoppeld aan de praktijk.

### Conclusie
De belangrijkste maatregelen zijn nu direct te koppelen aan de gevonden risico’s. Daardoor gaan we van analyse naar een echt ontwerp voor de pilot.
**Methode:** best practice onderzoek, ontwerpend onderzoek, koppeling met de eerder gemaakte risicoanalyse


## Scope
Beschrijf hier wat wel en niet binnen het onderzoek valt.
### Binnen scope
- Literatuur- en regelgevingreview (privacywetgeving, ethiek, relevante standaarden).
- Analyse van de huidige prototype-architectuur: datastromen, opslaglocaties, toegangscontrole en APIs.
- Threat modelling en risico-classificatie (impact & waarschijnlijkheid) voor de pilot‑scope.
- Opstellen van een beknopte DPIA (Data Protection Impact Assessment) gericht op de pilot.
- Kleine gebruikerstesten / interviews (3–6 deelnemers) voor scenario‑validatie van aannames.

### Buiten scope
- Volledige productie-deployments, load‑testing en schaalbare infrastructuurwerkzaamheden.
- Grootschalige datasetacquisitie of scraping buiten de pilot‑omvang.
- Juridische certificering of bindende compliance‑adviezen (we leveren onderbouwde aanbevelingen, geen juridisch advies).
- Integraties met externe commerciële APIs buiten demonstratie‑connectors.

## Verwachte resultaten
Beschrijf wat het onderzoek uiteindelijk moet opleveren.  
Bijvoorbeeld:
Wat we concreet opleveren (versimpeld):

- `Risks-and-mitigations.md`: gecombineerde lijst met risico’s en de bijbehorende mitigaties (kernlevering).
- `ThreatModel.drawio` of `ThreatModel.png`: datastromen en korte threat‑model diagrammen.
- `DPIA-summary.md`: beknopte DPIA voor de pilot (samenvatting, geen uitgebreid sjabloon).
- `Validation-checklist.md`: korte checklist met de belangrijkste tests om mitigaties te controleren.
- `Slides.md`: korte presentatie (5–10 slides) met de belangrijkste conclusies (optioneel).

Opmerking: Ik heb de losse `Mitigations.md` en het grote `Research-risk-report.pdf` verwijderd uit de lijst, omdat ze in deze pilot redundant zijn en onnodig veel werk kosten. Het belangrijkste resultaat is een duidelijk en uitvoerbaar `Risks-and-mitigations.md` gecombineerd met een korte DPIA en een eenvoudige validatiecheck.

- Organisatie: Fashion police project
- Frontend: eenvoudige webpagina's (HTML/CSS en lichte JavaScript)
- Backend: Python
- Gebruikers: proefpersonen die foto’s uploaden of camera‑beelden gebruiken
- Technische omgeving: opslag van afbeeldingen, ML‑servers en API‑endpoints

## Probleemstelling
De app verwerkt mogelijk persoonsgegevens (foto’s) en geeft automatische uitkomsten. Dit kan leiden tot:
- privacyproblemen (herkenbaarheid, bewaartermijnen),
- ethische problemen (bias, discriminatie),
- veiligheidsproblemen (toegang en datalekken).

We willen weten welke maatregelen nodig zijn om veilig en verantwoord een pilot uit te voeren.

## Doel van het onderzoek
Het doel is:
- een duidelijk overzicht van de belangrijkste risico’s te maken;
- praktische maatregelen voor te stellen die het risico verminderen;
- te bepalen onder welke voorwaarden een gecontroleerde pilot veilig kan draaien.

## Hoofdvraag
Hoe kan de Fashion Police-applicatie verantwoord worden ontworpen?

## Deelvraag 1
Wat is de Fashion Police-applicatie en in welke context wordt deze gebruikt?
**Methode:** documentanalyse, systeemanalyse

## Deelvraag 2
Wat betekent verantwoord ontwerpen binnen het Fashion Police-project?

### Inleiding
Bij deze deelvraag wordt onderzocht wat het precies betekent dat de Fashion Police-applicatie verantwoord is ontworpen. Dat gaat niet alleen over of de techniek werkt, maar ook over hoe het systeem omgaat met privacy, eerlijkheid, veiligheid en duidelijkheid voor de gebruiker.

### Criteria
Een applicatie kan als verantwoord worden gezien als aan een aantal basisvoorwaarden is voldaan:

- **Doelbinding:** de applicatie gebruikt gegevens alleen voor het afgesproken doel.
- **Dataminimalisatie:** er wordt niet meer data verwerkt dan echt nodig is.
- **Privacy en toestemming:** gebruikers moeten weten welke data wordt gebruikt en waarom.
- **Veiligheid:** gegevens moeten goed beschermd zijn tegen misbruik of datalekken.
- **Transparantie:** het moet duidelijk zijn hoe de applicatie tot een uitkomst komt.
- **Eerlijkheid:** het systeem mag geen onnodige vooroordelen of oneerlijke uitkomsten geven.
- **Menselijke controle:** er moet ruimte zijn om uitkomsten te bekijken, te beoordelen of te corrigeren.
- **Betrouwbaarheid:** de applicatie moet logisch, stabiel en controleerbaar werken.

### Toepassing op het project
Voor Fashion Police betekent dit dat we moeten kijken of beeldmateriaal veilig wordt verwerkt, of gezichten en andere gevoelige onderdelen zo veel mogelijk buiten beschouwing blijven, en of de uitkomst niet te snel als waarheid wordt gepresenteerd. Ook moet duidelijk zijn wat de gebruiker wel en niet van de applicatie kan verwachten.

Daarnaast is het belangrijk dat het systeem uitlegbaar blijft. Een gebruiker of onderzoeker moet globaal kunnen begrijpen op basis van welke kenmerken de applicatie een voorspelling maakt. Als dat niet duidelijk is, wordt het lastiger om het systeem verantwoord te noemen.

### Conclusie
Verantwoord ontwerpen binnen het Fashion Police-project betekent dat de applicatie niet alleen technisch goed werkt, maar ook zorgvuldig omgaat met data, eerlijk blijft in de uitkomst en duidelijk is over de beperkingen. Deze criteria vormen de basis om later te beoordelen of het systeem veilig en verantwoord genoeg is voor gebruik.
**Methode:** literatuuronderzoek, analyse van richtlijnen en theorie

## Onderzoeksmethoden
Kort hoe we dit doen:

- Documentanalyse: we lezen de bestaande project‑documenten en technische beschrijvingen.
- Literatuuronderzoek: we zoeken naar relevante artikelen en richtlijnen.
- Systeemanalyse: we tekenen datastromen en noteren waar data staat en hoe het beweegt.
- Threat modelling: we bedenken mogelijke aanvalsscenario’s en beoordelen hun impact.
- Ethische analyse: we kijken naar bias en mogelijke nadelige gevolgen voor gebruikers.
- Ontwerpend onderzoek: we werken praktische oplossingen uit en toetsen die in kleine tests.

## Scope
Wat wel en niet bij dit onderzoek hoort.

### Binnen scope
- Literatuur en regelgeving check;
- Analyse van de prototype‑architectuur (datastromen en opslag);
- Kleine pilot‑analyse met voorbeelddata (geen productiegegevens);
- Threat modelling en risico‑classificatie binnen pilot‑scope;
- Gebruikersonderzoek in beperkte vorm (3–6 personen).

### Buiten scope
- Volledige productie‑deployments en schaalbaarheidstesten;
- Grootschalige datasetverzameling of scraping buiten de pilot;
- Juridische certificering of bindend juridisch advies;
- Grote integraties met externe commerciële systemen.

## Verwachte resultaten
Wat we concreet opleveren:

- `Risico-overzicht.md`: lijst met risico’s en korte toelichting;
- `ThreatModel.drawio` of PNG: datastromen en threat model diagrammen;
- `DPIA-sjabloon.md`: ingevulde DPIA voor de pilot‑scope;
- `Mitigations.md`: praktische maatregelen, gesorteerd op prioriteit;
- `ValidationPlan.md`: testcases en checks voor de pilot;
- Eindrapport met samenvatting en korte presentatie (5–10 slides).

## Relevantie
Waarom dit belangrijk is:

- Voor het project: helpt bij kiezen van veilige en haalbare features;
- Voor gebruikers: verkleint het risico op schade of onjuiste uitspraken;
- Voor de opdrachtgever: geeft een onderbouwd advies over doorgaan met een pilot;
- Voor kwaliteit: levert concrete maatregelen en controles voor development.

## Betrouwbaarheid
Hoe we zorgen dat het onderzoek betrouwbaar is:

- Gebruik meerdere informatiebronnen (wetenschap, richtlijnen, gesprekken);
- Leg onze aannames en stappen vast in de repo zodat anderen het kunnen controleren;
- Laat ten minste één medestudent of docent de DPIA en threat model reviewen;
- Test de belangrijkste mitigaties in een kleine pilot.

## Planning (kort)
Een mogelijke volgorde van werkzaamheden (zonder harde data):

- Stap 1: Oriëntatie en scope vaststellen (stakeholders, datakaart);
- Stap 2: Literatuur en regelgeving scannen;
- Stap 3: Systeemanalyse en datastromen tekenen;
- Stap 4: Threat modelling en mitigaties bepalen;
- Stap 5: DPIA en advies opstellen;
- Stap 6: Kleine pilot‑validatie en eindrapport maken.

## Voorbereiding (belangrijke aannames en basisinformatie)

### Aannames
- Team levert architectuurdetails en eenvoudige voorbeelddata;
- Pilot gebruikt geanonimiseerde of gestripte voorbeelden; geen gevoelige productiegegevens;

## Conclusie
Dit plan helpt ons om stap voor stap te onderzoeken welke risico’s er zijn en welke maatregelen we kunnen nemen. Zo kunnen we onderbouwd beslissen of en hoe we een pilot uitvoeren.

