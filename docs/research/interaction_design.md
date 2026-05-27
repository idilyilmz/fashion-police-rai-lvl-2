# Onderzoeksverslag - Interface methode

## Inleiding

Het Fashion Police project, is een experimenteel project. Er wordt op basis van kledingstijl voorspeld welke opleiding een persoon doet. Dit wordt gedaan door middel van Machine Learning en Artificial Intelligence modellen. Om de userflow te starten moet een interface methode gekozen worden. Dit onderzoek bepaald welke interface methode bruikbaar zijn, hoe gebruikers op deze methode reageren en maak een beslissing welke het beste werkt voor de huidige staat van het project.

## Samenvatting

In dit onderzoek is gekeken welke interface methode het meest geschikt is om een foto te maken voor classificatie op kledingstijl binnen het Fashion Police project, en om gemaakte classificaties achteraf te kunnen corrigeren. Op basis van literatuuronderzoek zijn drie methodes geselecteerd: gesture control, touch screen control en fysieke knoppen. Andere opties zoals spraakbesturing en smartphone bediening bleken ongeschikt. De gekozen methode moet een duidelijke trigger geven, de gebruiker de mogelijkheid geven om op afstand te staan en eenvoudige navigatie voor foutcorrecties ondersteunen.

Uit de observaties tijdens AI020 blijkt dat gesture control redelijk werkt, maar foutieve triggers kan opleveren. Ook hinderde de gekozen handbeweging de werking van het segmentatiemodel en is deze methode ongeschikt voor het corrigeren van het systeem.

Touch screen control voorkomt valse triggers en werkt goed voor correcties, maar is in de huidige opstelling (met de Raspberry Pi 5) te traag en niet goed op afstand te plaatsen.

Fysieke (draadloze) knoppen blijken in de test het beste te functioneren. Deze methode heeft geen onbedoelde triggers, biedt volledige vrijheid om afstand te nemen van de camera en bevat voldoende knoppen om makkelijk acties te corrigeren. De conclusie is dan ook dat fysieke knoppen de beste en meest betrouwbare interactiemethode vormen voor het huidige Fashion Police project, eventueel ondersteund door gesture control als een secundaire trigger voor het uitsluitend maken van een foto.

## Hoofd- en deelvragen

### Hoofdvraag

Welke interface methode werkt het beste voor het maken van een foto voor het classificeren van gebruikers op kledingstijl en het corrigeren van de classificatie in het Fashion Police project?

### Deelvragen

1. Wat zijn de requirements van de interface van het Fashion Police project? (Case Study/Literatuuronderzoek)
2. Welke interface methode zijn er publiek beschikbaar? (Literatuuronderzoek)
3. Welke methode zijn bruikbaar voor Fashion Police? (Observaties/Gebruikerstest)
    - Gesture control
    - Touch screen control
    - Fysieke knoppen
4. Welke methode werkt het best voor Fashion Police? (Observaties/Gebruikerstest)

## Wat zijn de requirements van de interface van het Fashion Police project?

De manieren van interacteren met het systeem moeten aansluiten bij de behoefte van de gebruikers van het systeem (Admin, 2025). Bij dit project moet dat zijn:

- Een trigger voor het maken van een foto.
- De mogelijkheid voor de gebruiker om afstand te nemen van de camera van het systeem
- Een manier om het systeem te corrigeren op de classificatie die gemaakt is.

## Welke interface methode zijn er publiek beschikbaar?

Voor het interacteren met vergelijkbare systemen, zoals interactieve installaties of fotohokjes, zijn er diverse interface methodes publiek beschikbaar. Binnen de context van het Fashion Police project moet de methode het mogelijk maken om de camera op afstand te triggeren en het systeem achteraf te kunnen corrigeren. Op basis hiervan komen de volgende drie relevante methodes naar voren:

- **Gesture control**(Uzegbu, 2024): Het bedienen van het systeem door middel van lichaamsgebaren. Dit stelt de gebruiker in staat om op afstand acties uit te voeren zonder fysiek contact te maken met apparatuur.
- **Touch screen control**(Uzegbu, 2024): Een veelgebruikte en intuïtieve methode waarbij de interactie direct via een beeldscherm verloopt. Dit is laagdrempelig, maar vereist doorgaans wel dat de gebruiker de hardware kan aanraken.
- **Fysieke knoppen/Keyboard control**: Het gebruik van externe (draadloze) knoppen of een afstandsbediening. Dit is een betrouwbare en robuuste methode die de gebruiker de vrijheid geeft om op elke gewenste afstand het systeem nauwkeurig te bedienen.

Naast de bovenstaande methodes zijn er nog alternatieven publiek beschikbaar, zijn voor dit onderzoek uitgesloten. Dit omdat deze niet voldoen aan de requirements van het Fashion Police project.

- **Voice control**(Uzegbu, 2024): Bediening via stemcommando's. Hoewel volledig handsfree, is dit in een rumoerige omgeving (zoals een evenement of beurs) vaak te storingsgevoelig.
- **Smartphone bediening**(Contributor, 2023): De gebruiker bestuurt het systeem via een webapp op de eigen telefoon. Dit voegt echter een extra drempel (scannen en inloggen) toe, wat de gebruikersdoorstroom kan vertragen.

De eerste drie methodes zijn geselecteerd om verder te onderzoeken en te testen op hun bruikbaarheid binnen de specifieke opstelling van dit project. Dit is gedaan door middel van simpele prototypes. De gesture control en touch screen control zijn vervolgens getest op de AI020 conference.

### Gesture control

De gesture control methode is getest op de AI020 conference op 16 april 2026. Het is getest met 9 verschillende gebruikers. De gesture die gekozen was, was handen omhoog naast het hoofd. Over het algemeen ging het erg goed. Het systeem reageerde snel en redelijk consistent. Het is bij 3 gebruikers moeizaam gegaan. Zij moesten het een aantal keer proberen. Ook is het de gesture control 4 keer getriggerd op momenten waar dit niet moest. Dit kwam vooral door mensen die hun haar nog even goed deden. Dit lijkt er op de gesture die was gekozen in deze demo. Maar ook een enkele keer toen een persoon heel dicht bij de camera stond.

De gesture die gekozen is, verhinderd wel het segmentation model. Het segmentatie model is niet getraind op personen die met hun handen omhoog staan. Hierdoor werd vaak het bovenlichaam niet gezien door het segmentatie model en dus niet meegenomen in de classificatie.

Voor het corrigeren van de applicatie is gesture control niet geschikt. In de conference demo zat ook de optie om het systeem te corrigeren. Deze was via gesture control niet te gebruiken. Er moet een manier zijn om de juiste optie te selecteren en deze vervolgens te bevestigen. Natuurlijk is het mogelijk om hier verschillende gestures voor te maken, maar aangezien de gesture control nu al moeizaam kan gaan, zijn de andere control opties voor het corrigeren van het systeem.

Kortom, is gesture control zeker een goede manier van interacteren met het systeem, maar er moet wel een gesture worden gekozen waarbij de handen langs het lichaam blijven. Ook moet het gecombineerd worden met een andere interactie methode voor het corrigeren van het systeem.

### Touch screen control

Ook het touch screen is getest bij AI020. Dit werkte echter niet goed tijdens de conference. Het scherm ging hier niet aan. Het probleem is de manier van aansluiten. Normaal gaat dit via usb-c aan het apparaat waar de applicatie op draait. Aangezien de applicatie draait op een Raspberry Pi 5, is er geen usb-c port vrij. Om het scherm toch werkend te krijgen kan het scherm stroom krijgen via usb-c, uit bijvoorbeeld de muur of een powerbank en kan het scherm aangesloten worden op de Pi via HDMI. Dit heeft wel impact op het gebruik van het scherm. Het scherm is op deze manier erg 'unresponsive'. Tijdens de conference ging het zelfs helemaal niet aan. Ook op een windows apparaat is het scherm op deze wijze even unresponsive.

Een ander probleem is de afstand waarop gebruikers staan. Als touch screen controls gebruikt willen worden moet de camera **niet** op het scherm staan. De camera zal op een afstand moeten staan, zodat de gebruiker kan klikken terwijl die nog goed zichtbaar is op beeld. Een tweede mogelijkheid is een korte timer. De gebruiker klikt op de 'neem foto' knop en neemt vervolgens plaats op een afstandje van de camera. Dit kan wel gevoeliger zijn, aangezien de foto ook gemaakt kan worden wanneer de gebruiker nog niet op de plaats staat.

Wel heeft touch screen het voordeel dat er geen foutieve triggers voor kunnen komen, zoals dit bij gesture control gebeurt. Ook als probleem van het slecht reageren opgelost kan worden, zou het moeizaam triggeren opgelost moeten zijn. Het is tenslotte gewoon een knop.

Ook voor het corrigeren van het systeem is het een erg goede optie. Het geeft volledige controle over het systeem. Het is heel simpel mogelijk om de juiste optie te selecteren.

Dus, is touch screen een goede manier van interacteren met het systeem? Momenteel niet, maar dat zou het wel kunnen zijn. Als de setup zo gemaakt wordt dat het scherm en camera los van elkaar kunnen staan en de 'unresponsiveness' opgelost kan worden, is het een hele zekere optie.

### Fysieke knoppen/keyboard control

Fysieke knoppen kunnen ook goed gebruikt worden als interactie methode voor de Fashion Police applicatie. Er is voor dit onderzoek een draadloos bluetooth keyboard met 4 knoppen beschikbaar. Door middel van dit keyboard is het erg simpel om de applicatie te bedienen. Het keyboard is draadloos, dus er kan makkelijk afstand genomen worden van de camera om compleet in beeld te komen. Er zijn geen foutieve triggers zoals bij de gesture control. Dit maakt het een goede optie.

Ook voor het corrigeren van het systeem is het goede optie. De overige 3 knoppen op het keyboard kunnen makkelijk gebruikt worden voor het selecteren en bevestigen van de juiste optie. 1 knop voor het selecteren van de volgende optie in de lijst, 1 voor het selecteren van de vorige en 1 voor het bevestigen. Wel moet dit dan goed worden aangegeven in bijvoorbeeld, de UI van de applicatie of door middel van icoontjes op het keyboard.

Natuurlijk kan dit allemaal ook gedaan worden met een normaal keyboard als het bluetooth keyboard niet beschikbaar is. Wel kan het dan onduidelijk zijn, aangezien er veel meer knoppen op een normaal keyboard zitten.

Kortom, fysieke knoppen zijn een hele goede optie voor het interacteren met het systeem. Wel moeten de controls goed worden verduidelijkt.

## Welke methode werk het beste voor de applicatie?

De fysieke knoppen zijn de beste manier van interacteren met het Fashion Police systeem. Zowel voor het maken van een foto, als voor het corrigeren van het systeem. Er zijn weinig minpunten aan deze methode. Er kan goed afstand genomen worden van de camera en er is geen mogelijk voor foutieve triggers. Er moet alleen wel goed duidelijk gemaakt worden wat alle knoppen doen.

Eventueel kan het gecombineerd worden met gesture control. Zo kan het systeem nog steeds goed gebruikt worden als de fysieke knoppen niet beschikbaar zijn. Door middel van gesture control kan namelijk nog steeds goed afstand genomen worden van de camera. Met deze methode is het alleen niet mogelijk het systeem te corrigeren.

## Conclusie

De requirements voor de interface methode voor het Fashion Police project zijn: Een trigger voor het maken van een foto, de mogelijkheid om afstand te nemen van de camera en een manier om het systeem te corrigeren.

Een aantal methodes die publiek beschikbaar en bruikbaar voor dit project zijn: Gesture control, touch screen control en fysieke knoppen/keyboard.
Andere publiek beschikbare methodes die minder geschikt zijn voor Fashion Police zijn: Voice control, smartphone control.

Gesture control is een goede manier van een foto maken. Alleen kan het systeem niet gecorrigeerd worden via deze methode.

Touch screen control kan een goede manier zijn van het interacteren met het systeem, mits de 'unresponsiveness' opgelost kan worden en het scherm op een afstand van de camera gezet kan worden.

De fysieke knoppen zijn de beste manier van interacteren met het Fashion Police systeem. Er zijn geen minpunten.

## Bronvermelding

Admin. (2025, November 11). A practical guide to interaction model design. MLTech Soft. <https://mltechsoft.com/blog/practical-guide-interaction-model-design/>  
Uzegbu, C. (2024, August 7). Interaction in HCI: Principles, types, and examples - LogRocket Blog. LogRocket Blog. <https://blog.logrocket.com/ux-design/interaction-hci-principles-types-examples/>  
Contributor, T. (2023, April 11). mobile UI (mobile user interface). Search Mobile Computing. <https://www.techtarget.com/searchmobilecomputing/definition/mobile-UI-mobile-user-interface?utm_source=chatgpt.com>
