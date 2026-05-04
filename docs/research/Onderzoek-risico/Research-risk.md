


## Titel
**Risicoanalyse en privacy‑impact van de Fashion Police‑applicatie**

## Aanleiding
Wij hebben een Fashion Police‑app gemaakt die beelden van personen verwerkt en ML‑modellen gebruikt om kledingitems te analyseren en classificaties te geven. Omdat dit type gegevens privacyrisico's, bias en mogelijke misinterpretatie kan veroorzaken, is een systematische risicoanalyse en ontwerpbeoordeling nodig voordat we verder gaan met de app of hem breder laten gebruiken. Dit document laat zien welke risico's we hebben gevonden en welke ontwerpkeuzes daarbij passen.

## Context
Wij hebben dit onderzoek binnen de projectgroep opgezet rond een prototype webapplicatie met bijbehorende backend(s) en dataset.

- Organisatie: studentproject / onderzoeksgroep
- Organisatie: studentproject / onderzoeksgroep
- Frontend: prototype UI — eenvoudige HTML/CSS of server‑rendered templates (geen volledige SPA). Eventueel lichte JavaScript voor upload/preview.
- Backend: Python‑gebaseerde services (zie `main.py` / `src/`); ML‑pipeline draait lokaal in een virtualenv. Modelbestanden in de repo tonen gebruik van PyTorch/YOLO (bijv. `yolo11n.pt`).
- Model & ML stack: PyTorch / YOLO‑gebaseerde modellen (lokale .pt checkpoints), script‑based preprocessing en inferentie.
- Opslag en data: afbeeldingen en tussenresultaten worden in de repository‑structuur of op het bestandssysteem bewaard (gebruik `checkpoints/`, `dataset/`); metadata en logs zijn bestandgebaseerd in dit prototype.
- Gebruikers: proefpersonen en testgebruikers die foto’s uploaden of camera‑feeds gebruiken; authenticatie is prototype‑niveau (ontwikkelaars-/studentaccounts) tenzij verder uitgewerkt.

## Probleemstelling
De app verwerkt (mogelijke) persoonsgegevens en genereert automatische classificaties. Dat zorgt voor risico's rond privacy (identificeerbaarheid, bewaartermijnen), ethiek (bias en discriminatie) en veiligheid (toegangscontrole, datalekken). We moesten daarom uitzoeken welke maatregelen nodig zijn om de app op een verantwoorde manier te gebruiken.

## Doel van het onderzoek
Wij hebben dit onderzoek gedaan om:
- een overzicht te maken van privacy‑, ethische en technische risico’s;
- praktische mitigaties en ontwerpaanbevelingen voor te stellen (privacy by design, security hardening, dataset governance);
- te bepalen of en onder welke voorwaarden we de app verantwoord kunnen gebruiken.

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
Hoe kan de Fashion Police-applicatie verantwoord genoeg worden ontworpen?

### Inleiding
Bij deze deelvraag gebruiken we de risicoanalyse die we al hebben gemaakt als basis. We kijken niet meer alleen naar een algemene uitleg van verantwoord ontwerpen, maar vooral naar wat dat concreet betekent voor deze app en de versie die we hebben gemaakt.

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
Voor Fashion Police betekent dit dat we per risico uit de analyse kijken wat er in de praktijk moet kloppen. Denk aan beeldverwerking, opslag, toegang, uitleg van de output en het zo klein mogelijk houden van gevoelige data. We willen dus weten of de app in de versie die we hebben gemaakt echt verantwoord gebruikt kan worden, niet alleen of dat in theorie zo klinkt.

Daarnaast is het belangrijk dat het systeem uitlegbaar blijft. Een gebruiker of onderzoeker moet globaal kunnen begrijpen op basis van welke kenmerken de applicatie een voorspelling maakt. Als dat niet duidelijk is, wordt het lastiger om het systeem verantwoord te noemen.

### Conclusie
Verantwoord ontwerpen binnen het Fashion Police-project betekent hier dat de app op de punten uit de risicoanalyse goed genoeg scoort om in onze versie te gebruiken. De nadruk ligt dus op de echte toepassing: data, veiligheid, uitleg, controle en betrouwbaarheid in deze concrete app.
**Methode:** literatuuronderzoek, analyse van richtlijnen en theorie, koppeling met de eerder gemaakte risicoanalyse

![Risico‑matrix: impact vs waarschijnlijkheid](./images/risk-matrix.svg)
_Figuur: risico‑matrix — snel overzicht van welke risico's prioriteit hebben._

## Deelvraag 3
Welke risico’s uit de eerder gemaakte analyse zijn het belangrijkst voor de Fashion Police-app die we hebben gemaakt en hoe werken die door in het ontwerp?

### Inleiding
In deze deelvraag gebruiken we de risicoanalyse als vertrekpunt. Daarbij kijken we niet alleen naar algemene risico’s, maar ook naar de echte onderdelen van de app die we hebben gemaakt: welke data we beschermen, welke dreigingen kunnen optreden, waar de kwetsbaarheden zitten en hoe groot de impact is.

### Wat beschermen we?
De belangrijkste assets voor Fashion Police zijn:

- de beelden van gebruikers;
- de afgeleide kledingkenmerken;
- de modeluitkomsten en voorspellingen;
- logdata en technische gegevens;
- de toegang tot de API’s, opslag en modellen.

### Belangrijkste risico’s
De belangrijkste risico’s binnen dit project zijn:

- **Information disclosure:** beelden, logs of modeldata kunnen uitlekken.
- **Tampering:** iemand kan data of modeluitkomsten aanpassen.
- **Spoofing:** iemand kan zich voordoen als een geldige gebruiker of bron.
- **Denial of service:** de app of API kan overbelast raken.
- **Privacyrisico’s:** beelden kunnen personen herkenbaar maken, ook als dat niet de bedoeling is.
- **Bias en oneerlijke uitkomsten:** het model kan onbedoeld vooroordelen versterken of bepaalde groepen anders behandelen.
- **Onjuiste interpretatie:** gebruikers kunnen de output te serieus nemen of verkeerd begrijpen.

### Aandachtspunten voor het ontwerp
Om deze risico’s te verkleinen, moet het ontwerp op een paar dingen letten:

- Alleen gegevens gebruiken die echt nodig zijn voor de functie van de app.
- Beelden zo verwerken dat gevoelige onderdelen, zoals gezichten, zo min mogelijk centraal staan.
- Duidelijk maken dat de uitkomst een inschatting is en geen vaststaand oordeel.
- Goed nadenken over opslag, toegang en verwijdering van data.
- Het systeem testbaar en controleerbaar houden, zodat fouten sneller zichtbaar worden.
- Bij voorkeur een mens laten meekijken bij belangrijke uitkomsten of beslissingen.

### Risico-inschatting
De risico’s worden niet alleen op gevoel beoordeeld, maar ook op:

- kans dat het misgaat;
- impact als het misgaat;
- hoe snel een probleem ontdekt wordt;
- hoe makkelijk een probleem uit te buiten is;
- hoe vaak het systeem met die dreiging in aanraking komt.

Daarmee kunnen we beter bepalen welke risico’s voor de app het zwaarst wegen.

### Toepassing op het project
Voor Fashion Police betekent dit dat we per risico kijken welk onderdeel van de app erbij hoort. De DPIA-summary (sectie 2-4) geeft een complete inventaris:
- **Hoge risico's**: herkenbare gezichten in opslag, ongeautoriseerde toegang, bias, verkeerde interpretatie
- **Gemiddelde risico's**: langdurige bewaring, onnauwkeurige logs, datalekken in transit

Per risico is gedefinieerd welke data-asset betrokken is en hoe groot het restrisico is na mitigatie.

### Conclusie
De grootste aandachtspunten in het ontwerp van Fashion Police komen nu rechtstreeks uit de risicoanalyse en DPIA: data beschermen, dreigingen beperken, kwetsbaarheden verkleinen en de impact van fouten goed inschatten. In deze deelvraag verzamelen we dus vooral de onderbouwing voor de volgende stap.
**Methode:** risicoanalyse, threat modelling, literatuuronderzoek, koppeling met de eerdere analyse

![Top risico's - prioriteitsoverzicht](./images/top-risks.svg)
_Figuur: schematische weergave van top‑3 risico's (herkenbaarheid, bias, interpretatie)._ 

## Deelvraag 4
Welke ontwerpkeuzes en maatregelen lossen de belangrijkste risico’s uit de analyse op en maken de Fashion Police-applicatie beter voor de versie die wij hebben gemaakt?

### Inleiding
In deze deelvraag gaan we van informatie naar advies en ontwerp. Hier gebruiken we de eerdere deelvragen om echte keuzes te maken voor de app: wat bouwen we wel, wat bouwen we niet, en welke maatregel werkt het beste voor welke dreiging?

### Ontwerpkeuzes
Voor een verantwoord ontwerp zijn vooral deze keuzes belangrijk:

- **Beperk de dataverwerking:** gebruik alleen de data die echt nodig is voor de functie van de applicatie.
- **Maak privacy zichtbaar in het ontwerp:** laat duidelijk zien welke data wordt gebruikt en waarom.
- **Verwerk beelden veilig:** sla beelden zo kort mogelijk op en scherm gevoelige onderdelen af waar dat kan.
- **Maak de output voorzichtig:** presenteer uitkomsten als inschatting, niet als harde waarheid.
- **Zorg voor controle:** laat een gebruiker of onderzoeker de uitkomst kunnen bekijken, aanpassen of afkeuren.
- **Houd het systeem uitlegbaar:** maak het duidelijk op basis van welke kenmerken het model werkt.

Bij privacy rond beeldmateriaal kunnen we daarbij verschillende opties tegen elkaar afwegen, zoals face blur, alleen het kledingdeel uitknippen, beelden direct verwijderen na verwerking, of verwerking zoveel mogelijk lokaal laten gebeuren. De vraag is niet alleen wat technisch kan, maar vooral wat in onze app de beste balans geeft tussen privacy en bruikbaarheid.

### Maatregelen
Naast ontwerpkeuzes zijn er ook praktische maatregelen nodig:

- Instellen van duidelijke bewaartermijnen voor afbeeldingen en resultaten.
- Toegangscontrole voor bestanden, modellen en API’s.
- Logging van belangrijke acties zonder gevoelige data onnodig op te slaan.
- Testen op bias, foutgevoeligheid en onverwachte uitkomsten.
- Mogelijkheid om data en resultaten weer te verwijderen.
- Duidelijke waarschuwingen of uitleg voor gebruikers over de beperkingen van het systeem.
- Face blur of andere anonimisering toepassen voordat beelden worden opgeslagen of gedeeld.
- Alleen de delen van een beeld bewaren die nodig zijn voor de analyse, bijvoorbeeld het kledinggedeelte.
- Een keuze maken tussen volledig automatisch verwerken of een stap met menselijke controle toevoegen bij gevoelige uitkomsten.

### Voorbeeld van een risico naar een maatregel
- Risico: brute force op inlog of API.
- Kwetsbaarheid: geen rate limiting.
- Maatregel: rate limiting, sterke login en monitoring.

- Risico: uitlekken van beelden of logs.
- Kwetsbaarheid: te brede toegang of slechte logging.
- Maatregel: beperkte toegang, veilige opslag, logging zonder gevoelige details en waar nodig face blur of automatische verwijdering.

- Risico: verkeerde interpretatie van de output.
- Kwetsbaarheid: te stellig gepresenteerde voorspelling.
- Maatregel: zachte formulering, uitleg en menselijke controle.

- Risico: herkenbare gezichten op opgeslagen beelden.
- Kwetsbaarheid: beelden worden opgeslagen zonder anonimisering.
- Maatregel: face blur, crop op kledinggebied, of direct verwijderen na verwerking.

### Toepassing op het project
Voor Fashion Police betekent dit dat we een advies kunnen schrijven waarin we per risico aangeven welke ontwerpkeuze het best past. De adviesmatrix.md bevat deze afwegingen: per risico laten we zien welke opties er zijn (van onhaalbaar tot volledig haalbaar) en waarom we voor bepaalde keuzes gaan:

- **Herkenbare gezichten**: Face blur + crop (best balans privacy/bruikbaarheid)
- **Te veel privé-info**: Automatische crop op kledinggebied
- **Beeldverwerking buiten**: Verwerking in eigen backend
- **Te stellige output**: Resultaat als "inschatting" met uitleg tonen
- **Gebruiker begrijpt niet**: Visuele preview (origineel + bewerkt + resultaat)
- **Model ziet te veel**: Segmentatie op persoon + focus kleding
- **Verantwoording aantonen**: Tussenstappen zichtbaar + demo-modus

De DPIA-summary (sectie 3) toont welke concrete technische, UI en organisatorische maatregelen we gaan implementeren.

### Conclusie
De belangrijkste maatregelen zijn nu direct te koppelen aan de gevonden risico's en kwetsbaarheden uit de analyse. De adviesmatrix en DPIA samen geven een volledig beeld: van analyse naar keuze-overzicht naar concrete implementatie.
**Methode:** best practice onderzoek, ontwerpend onderzoek, koppeling met de eerder gemaakte risicoanalyse, adviesmatrix en DPIA-beoordeling

![Roadmap: proof‑of‑concept → implementatie → tests → user validation](./images/timeline.svg)
_Figuur: voorgestelde implementatietijdlijn._


## Scope
Beschrijf hier wat wel en niet binnen het onderzoek valt.
### Binnen scope
- Literatuur- en regelgevingreview (privacywetgeving, ethiek, relevante standaarden).
- Analyse van de huidige prototype-architectuur: datastromen, opslaglocaties, toegangscontrole en APIs.
- Threat modelling en risico-classificatie (impact & waarschijnlijkheid) voor de app-versie.
- Opstellen van een beknopte DPIA (Data Protection Impact Assessment) gericht op de app.
- Kleine gebruikerstesten / interviews (3–6 deelnemers) voor scenario‑validatie van aannames.

### Buiten scope
- Volledige productie-deployments, load‑testing en schaalbare infrastructuurwerkzaamheden.
- Grootschalige datasetacquisitie of scraping buiten de app-versie.
- Juridische certificering of bindende compliance‑adviezen (we leveren onderbouwde aanbevelingen, geen juridisch advies).
- Integraties met externe commerciële APIs buiten demonstratie‑connectors.

## Verwachte resultaten

Dit onderzoek levert de volgende documenten op:
- [research-risk.md](Research-risk.md): hoofddocument met context, deelvragen, risicoanalyse, conclusies en visuele samenvatting van het onderzoek.
- [`Adviesmatrix.md`](adviesmatrix.md): overzicht waarin we per risico de mogelijke ontwerpkeuzes tegen elkaar afwegen.
- [`DPIA-summary.md`](DPIA-summary.md): beknopte DPIA voor de app (samenvatting, geen uitgebreid sjabloon).

Opmerking: Dit zijn de kernleveringen van het onderzoek. Ze vormen samen een volledig verhaal: van context (deelvraag 1) naar criteria en risico's (deelvragen 2-3) naar concrete ontwerpkeuzes (deelvraag 4 + adviesmatrix) naar privacy-impact beoordeling (DPIA-summary).

## Bronnenvermelding

Voor een duidelijk overzicht van waar de informatie vandaan komt, zie [Bronnen.md](Bronnen.md). Daarin staat apart vermeld wat uit eigen projectanalyse komt, wat uit interne documenten komt en wat uit externe webbronnen is gehaald.

## Conclusie

Samenvattend: de Fashion Police‑applicatie is een nuttige verkenning van beeldgebaseerde classificatie, maar brengt reële privacy‑, ethische en technische risico's met zich mee. Binnen een onderwijs‑ en onderzoekscontext kan de applicatie verantwoord gebruikt worden mits de in dit document en de bijlagen voorgestelde mitigaties worden doorgevoerd. De belangrijkste voorwaarden zijn: dataminimalisatie, anonimisering of het beperken van herkenbaarheid (bijv. face blur of crop), duidelijke bewaartermijnen, toegangscontrole en transparante presentatie van uitkomsten als inschattingen in plaats van feiten.

Kernpunten:
- De hoogste risico's betreffen herkenbaarheid van personen, bias in modellen en onjuiste interpretatie door gebruikers.
- Technische maatregelen (anonimisering, korte bewaartermijnen, veilige opslag, rate limiting) zijn effectief maar moeten worden gecombineerd met organisatie‑ en UI‑maatregelen (uitleg, menselijke controle, beleid voor verwijdering).
- Een beknopte DPIA en een adviesmatrix helpen prioriteren welke maatregelen eerst genomen moeten worden.

## Aanbevelingen (kort)

- Implementeer face blur of crop op kledinggebied vóór opslag.
- Verwijder bronbeelden direct na training wanneer mogelijk; bewaar alleen afgeleide kenmerken.
- Presenteer modeluitkomsten als "inschatting" met toelichting en onzekerheidsindicatie.
- Voeg een menselijke review‑stap toe voor gevoelige of stellig geclassificeerde uitkomsten.
- Voer bias‑tests uit op de dataset en check modeluitkomsten per relevante subgroep.
- Stel bewaartermijnen en toegangsregels vast en log acties zonder gevoelige data.



