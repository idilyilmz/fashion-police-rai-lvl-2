# UI Design

## 1. Inleiding

De UI van de applicatie moet aansluiten op de gekozen interactie methode die uit het interaction design onderzoek komen. Dit document behandeld de keuzes gemaakt in de UI design op basis van die gekozen methode.

## 2. Interaction Design Onderzoek

Uit het interaction design onderzoek bleek dat fysieke knoppen/keyboard control de beste optie was voor het gebruiken van de Fashion Police applicatie. De UI moet hier op aansluiten. De fysieke knoppen bestaan uit vier knoppen op een rij. De knoppen bevatten geen icoontjes.

## 3. Impact op Design

### 3.1 Requirements voor de UI

- De UI moet duidelijkheid geven wat de knoppen doen.
- De UI moet duidelijk maken dat de knoppen gebruikt kunnen worden.
- De UI moet duidelijk maken dat ook een normaal (draadloos) toetsenbord gebruikt kan worden als fallback, als de knoppen niet beschikbaar zijn.

### 3.2 User Interface Elementen

- Icoon van de knoppen om duidelijk te maken dat de knoppen gebruikt kunnen worden.
- Instructies dat de rode knop een foto maakt.
- Cijfers op de knoppen in het icoon op de 'user correction' pagina, om duidelijk te maken welke knop aan welke opleiding gekoppeld is.
- Mappings voor normale (draadloze) toetsenborden.

## 4. Huidige Implementatie

### 4.1 Design Keuzes in Huidige Staat

![current-ui](../images/current-ui.png)
De huidige UI ziet er zo uit. Er wordt duidelijk gemaakt dat de rode knop een foto maakt. De andere knoppen kunnen gebruikt worden om de stream te starten en stoppen. Deze worden niet in de UI aangegeven aangezien dit operations zijn voor de 'admin'/persoon die de demo geeft van het project.

![current-user-correction](../images/current-user-correction.png)
Het scherm waar gebruikers het systeem kunnen corrigeren ziet er zo uit. De vier knoppen zijn nu direct gekoppeld aan een opleiding. Dit werkt nu, omdat het systeem in huidige staat maar vier opleidingen ondersteund. Als de applicatie wordt opgeschaald moet dit veranderen. Ook de mappings voor normale (draadloze) toetsenborden worden hier duidelijk gemaakt.

## 5. Future UI Design

Als het project opgeschaald wordt moet de manier van het systeem corrigeren veranderd worden. Vier opleidingen zal dan waarschijnlijk niet meer genoeg zijn en de directe mappings werken dan niet meer. Er moet dan een lijst gemaakt worden, waar door middel van de knoppen doorheen gescrold kan worden en op bevestig geklikt kan worden. Er moet duidelijk zijn welke optie momenteel ge-highlight is. De meest linker knop is voor omlaag, de tweede van links voor het bevestigen en de derde van links voor omhoog. Dit moet worden aangegeven in het icoon van de knoppen.
Dit ziet er dan ongeveer zo uit:
![future-user-correction](../images/future-user-correction.png)
