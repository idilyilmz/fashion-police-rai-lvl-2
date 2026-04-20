# Onderzoeksverslag - Interface methode

## Inleiding

Het Fashion Police project, is een experimenteel project. Er wordt op basis van kledingstijl voorspeld welke opleiding een persoon doet. Dit wordt gedaan door middel van Machine Learning en Artificial Intelligence modellen. Om de userflow te starten moet een interface methode gekozen worden. Dit onderzoek bepaald welke interface methode bruikbaar zijn, hoe gebruikers op deze methode reageren en maak een beslissing welke het beste werkt voor de huidige staat van het project.

## Samenvatting

In dit onderzoek is gekeken welke interface methode het meest geschikt is om een foto te maken voor classificatie op kledingstijl binnen het Fashion Police project. Op basis van literatuuronderzoek zijn drie methodes gekozen: gesture control, touch screen control en fysieke knoppen. De gekozen methode moet in ieder geval een duidelijke trigger geven voor het maken van een foto en gebruikers de mogelijkheid geven om op afstand van de camera te staan.

Uit de observaties tijdens AI020 blijkt dat gesture control goed werkt. Het systeem reageert snel en meestal consistent. Wel kwamen er bij meerdere gebruikers foutieve of moeizame triggers voor. Daarnaast bleek de gekozen gesture (handen omhoog naast het hoofd) het segmentatie model te hinderen, waardoor delen van het bovenlichaam soms niet goed werden meegenomen in de classificatie. Touch screen control bleek in de huidige opstelling minder bruikbaar door technische beperkingen in de hardware aansluiting en de beperkte 'responsiveness' van het scherm. Wel heeft het veel potentie, omdat onbedoelde triggers minder snel voorkomen dan bij gesture control.

[Hier komt nog een samenvatting van fysieke knoppen en de conclusie]

## Hoofd- en deelvragen

### Hoofdvraag

Welke interface methode werkt het beste voor het maken van een foto voor het classificeren van gebruikers op kledingstijl?

### Deelvragen

1. Welke interface methode zijn bruikbaar voor de applicatie? (Case Study/Literatuuronderzoek)
2. Is gesture control een goede manier van interacteren met het systeem? (Observaties)
3. Is touch screen een goede manier van interacteren met het systeem? (Observaties)
4. Zijn fysieke knoppen een goede manier van interacteren met het systeem? (Observaties)
5. Welke methode werk het beste voor de applicatie? (Observaties)

## Welke interface methode zijn bruikbaar voor de applicatie?

De manieren van interacteren met het systeem moeten aansluiten bij de behoefte van de gebruikers van het systeem (Admin, 2025). Bij dit project moet dat zijn:

- Een trigger voor het maken van een foto.
- De mogelijkheid voor de gebruiker om afstand te nemen van de camera van het systeem
- **Eventueel** een manier om het systeem te verbeteren op de classificatie die gemaakt is.

De methodes gekozen voor dit onderzoek zijn:

- Gesture control
- Touch screen control
- Fysieke knoppen

## Is gesture control een goede manier van interacteren met het systeem?

De gesture control methode is getest op de AI020 conference op 16 april 2026. Het is getest met 9 verschillende gebruikers. De gesture die gekozen was, was handen omhoog naast het hoofd. Over het algemeen ging het erg goed. Het systeem reageerde snel en redelijk consistent. Het is bij 3 gebruikers moeizaam gegaan. Zij moesten het een aantal keer proberen. Ook is het de gesture control 4 keer getriggerd op momenten waar dit niet moest. Dit kwam vooral door mensen die hun haar nog even goed deden. Dit lijkt er op de gesture die was gekozen in deze demo. Maar ook een enkele keer toen een persoon heel dicht bij de camera stond.

De gesture die gekozen is, verhinderd wel het segmentation model. Het segmentatie model is niet getraind op personen die met hun handen omhoog staan. Hierdoor werd vaak het bovenlichaam niet gezien door het segmentatie model en dus niet meegenomen in de classificatie.

Kortom, is gesture control zeker een goede manier van interacteren met het systeem, maar er moet wel een gesture worden gekozen waarbij de handen langs het lichaam blijven.

## Is touch screen een goede manier van interacteren met het systeem?

Ook het touch screen is getest bij AI020. Dit werkte echter niet goed tijdens de conference. Het scherm ging hier niet aan. Het probleem is de manier van aansluiten. Normaal gaat dit via usb-c aan het apparaat waar de applicatie op draait. Aangezien de applicatie draait op een Raspberry Pi 5, is er geen usb-c port vrij. Om het scherm toch werkend te krijgen kan het scherm stroom krijgen via usb-c, uit bijvoorbeeld de muur of een powerbank en kan het scherm aangesloten worden op de Pi via HDMI. Dit heeft wel impact op het gebruik van het scherm. Het scherm is op deze manier erg 'unresponsive'. Tijdens de conference ging het zelfs helemaal niet aan. Ook op een windows apparaat is het scherm op deze wijze even unresponsive.

Een ander probleem is de afstand waarop gebruikers staan. Als touch screen controls gebruikt willen worden moet de camera **niet** op het scherm staan. De camera zal op een afstand moeten staan, zodat de gebruiker kan klikken terwijl die nog goed zichtbaar is op beeld. Een tweede mogelijkheid is een korte timer. De gebruiker klikt op de 'neem foto' knop en neemt vervolgens plaats op een afstandje van de camera. Dit kan wel gevoeliger zijn, aangezien de foto ook gemaakt kan worden wanneer de gebruiker nog niet op de plaats staat.

Wel heeft touch screen het voordeel dat er geen foutieve triggers voor kunnen komen, zoals dit bij gesture control gebeurt. Ook als probleem van het slecht reageren opgelost kan worden, zou het moeizaam triggeren opgelost moeten zijn. Het is tenslotte gewoon een knop.

Dus, is touch screen een goede manier van interacteren met het systeem? Momenteel niet, maar dat zou het wel kunnen zijn. Als de setup zo gemaakt wordt dat het scherm en camera los van elkaar kunnen staan en de 'unresponsiveness' opgelost kan worden, is het een hele zekere optie.

## Zijn fysieke knoppen een goede manier van interacteren met het systeem?

## Welke methode werk het beste voor de applicatie?

## Conclusie

[Schrijf hier de conclusie. Beantwoord de hoofd- en deelvragen en vat de belangrijkste bevindingen samen.]

## Bronvermelding

Admin. (2025, November 11). A practical guide to interaction model design. MLTech Soft. <https://mltechsoft.com/blog/practical-guide-interaction-model-design/>
