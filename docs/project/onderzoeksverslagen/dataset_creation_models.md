# herontwerpen van de dataset creatie voor een efficientere pipeline

## Inleiding

Het Fashion Police project is een experimenteel AI-project waarbij wordt geprobeerd om op basis van kledingstijl te voorspellen welke opleiding/richting iemand doet. Dit wordt gedaan met een zelf getrainde AI. Het systeem gebruikt camerabeelden van personen en analyseert de kleding die in beeld te zien is.

Om dit goed te kunnen doen, is er een bruikbare dataset nodig. Deze dataset bestaat uit afbeeldingen van personen waarbij de kleding goed zichtbaar is. Voor het maken van deze dataset gebruikt de applicatie een datasetcreatiepipeline. Deze pipeline zoekt personen in camerabeelden, knipt deze personen uit, controleert of ze goed in beeld staan en slaat de bruikbare afbeeldingen op.

In de huidige pipeline wordt YOLO gebruikt voor person extraction en MediaPipe voor standing detection. YOLO zoekt personen in beeld en maakt het mogelijk om deze personen uit het frame te knippen. MediaPipe wordt daarna gebruikt om met pose landmarks te controleren of iemand goed genoeg staat om opgeslagen te worden.

Deze aanpak werkt, maar zorgt wel dat de pipeline uit meerdere modellen bestaat. Daardoor moeten er per frame meerdere stappen worden uitgevoerd. Dit maakt het systeem complexer en mogelijk minder efficiënt. Dat is vooral een probleem omdat de pipeline uiteindelijk zo soepel mogelijk moet draaien zodat het op de cpu v een raspberry pi 5 kan runnen.

Daarom onderzoekt dit verslag of de huidige YOLO + MediaPipe pipeline vervangen kan worden door één pose-model. Een pose-model kan mogelijk zowel bounding boxes als keypoints teruggeven. Daardoor kan hetzelfde model misschien gebruikt worden voor person extraction en standing detection. In dit onderzoek wordt gekeken of deze aanpak technisch werkt en of dit voordelen heeft voor snelheid, complexiteit en onderhoudbaarheid.

## Samenvatting

In dit onderzoek is gekeken of de huidige datasetcreatiepipeline van Fashion Police simpeler en efficiënter gemaakt kan worden. De huidige pipeline gebruikt YOLO voor person extraction en MediaPipe voor standing detection. Dit werkt, maar zorgt ervoor dat er twee aparte modellen per frame moeten draaien.

Daarom is onderzocht of deze pipeline vervangen kan worden door één pose model. Een pose model geeft naast keypoints ook bounding boxes terug. Daardoor kan hetzelfde model mogelijk gebruikt worden om personen te detecteren, uit te knippen en te controleren of iemand staat.

Uit de praktische test blijkt dat dit voor onze situatie werkt. Het pose model gaf bruikbare bounding boxes en keypoints terug. De one-model pipeline haalde gemiddeld 126ms per frame en ±7.9 FPS. De huidige YOLO + MediaPipe pipeline haalde gemiddeld 144 ms per frame en ±6.9 FPS. Daarmee was de one-model pipeline ongeveer 12,5% sneller.

De conclusie is dat de one-model pipeline de beste aanpak is om verder op door te bouwen. Deze pipeline is simpeler, heeft minder losse onderdelen en heeft een lagere latency. Wel moet deze aanpak nog verder getest en geoptimaliseerd worden op de Raspberry Pi 5 zelf.

## Onderzoeksvraag

Kan de huidige YOLO detectie + MediaPipe pose pipeline vervangen worden door één pose-model, zonder functionaliteit verlies en met betere performance?

## Deelvragen

- Welke taken voert de huidige YOLO + MediaPipe pipeline uit?
- In hoeverre kan een pose-model zowel person extraction als standing detection uitvoeren?
- Wat zijn de verschillen tussen de huidige pipeline en een one-model pipeline op het gebied van complexiteit, snelheid en onderhoudbaarheid?
- Welke pipeline is het meest geschikt om verder op door te bouwen?

## welke taken voert de huidige pipeline uit?

De huidige pipeline doet een paar dingen achter elkaar.

Eerst zoekt YOLO naar personen in een frame. Daarna worden slechte detecties weggefilterd, bijvoorbeeld als boxes te veel overlappen of als een persoon niet goed genoeg in beeld is. Als een detectie goed genoeg is, wordt die persoon uit het beeld geknipt en opgeslagen als losse afbeelding. Ook wordt er metadata klaargezet, zoals de tijd, de bounding box en soms een tracking ID.

Daarna wordt gekeken of iemand staat. Dat gebeurt nu niet met YOLO, maar met MediaPipe. MediaPipe gebruikt pose landmarks om te bepalen of een persoon een staande houding heeft. Alleen als dat goed genoeg is, mag een frame echt opgeslagen worden.

Als laatste worden gezichten geblurd voor privacy.

De huidige pipeline doet dus person detection, filtering, standing detection, opslag van afbeeldingen en metadata, en anonimisatie. Het belangrijke punt is dat dit nu met meerdere losse onderdelen gebeurt: YOLO voor person extraction en MediaPipe voor standing detection.

## In hoeverre kan een pose-model zowel person extraction als standing detection uitvoeren?

### Theoretisch

Volgens de Ultralytics documentatie geeft een pose-model niet alleen keypoints terug, maar ook de informatie van een object detectie, zoals de bounding box. In het pose format van Ultralytics bestaat een annotatie namelijk uit een class, bounding box-coördinaten en keypoint-coördinaten. Dat betekent dat een pose-model in theorie zowel person extraction als standing detection kan uitvoeren. Dat betekent dat hetzelfde model gebruikt kan worden om eerst een persoon in beeld te vinden en daarna met de keypoints te bepalen wat voor houding die persoon heeft. In dit geval is dat vooral belangrijk voor standing detection.

Daardoor zou het dus mogelijk kunnen zijn om de huidige pipeline, waarin YOLO wordt gebruikt voor person extraction en MediaPipe voor standing detection, te vervangen door één pose-model dat beide taken doet.

Dat zou een paar voordelen kunnen hebben. De pipeline wordt dan waarschijnlijk simpeler, omdat er minder losse onderdelen zijn die op elkaar moeten aansluiten. Ook kan het onderhoud makkelijker worden, omdat er nog maar met één model gewerkt wordt in plaats van twee. Daarnaast is het mogelijk dat dit ook scheelt in integratie en performance, al moet dat nog wel getest worden.

Dat een pose-model beide taken in kan uitvoeren, betekent nog niet meteen dat het in de praktijk ook goed genoeg werkt. Het model moet namelijk nog steeds:

- personen goed kunnen detecteren
- bruikbare keypoints geven
- standing detection betrouwbaar genoeg maken
- snel genoeg draaien binnen de huidige pipeline

### Praktisch

Dit ga ik praktisch testen door een pose-model direct te gebruiken voor beide taken. Daarbij kijk ik eerst of het model personen goed genoeg kan detecteren om person extraction te doen. Daarna kijk ik of de keypoints van datzelfde model goed genoeg zijn om te bepalen of iemand staat.

Hiervoor ga ik een pose-model draaien op beelden uit de huidige pipeline en de output bekijken. Daarbij let ik erop of het model duidelijke bounding boxes van personen geeft en of de keypoints bruikbaar genoeg zijn om standing detection op te baseren. Ook kijk ik naar de inference tijd, omdat het model uiteindelijk bruikbaar moet zijn binnen een lichte datasetcreatie pipeline.

Op die manier wordt duidelijk of één pose-model deze twee taken in onze situatie kan combineren.

### Resultaat van de praktische test

In het praktische deel heb ik een pose model gebruikt om beide taken tegelijk uit te voeren. Tijdens deze test gaf het model zowel bounding boxes van personen als pose keypoints terug. Daardoor kon hetzelfde model worden gebruikt voor person extraction en standing detection.

Uit de test bleek dat dit werkt. Het model kan personen detecteren en de keypoints waren bruikbaar genoeg om te bepalen of iemand stond. Daarmee is voor onze situatie bewezen dat één pose model deze twee taken kan combineren.

Tijdens de test had het model een gemiddelde inference van 126ms per frame en ±7.9 FPS.

code is te vinden in [1-model-test-code](tests\pose_pipeline\test_pose_1model.py)

## Wat zijn de verschillen tussen de huidige pipeline en een one-model pipeline op het gebied van complexiteit, snelheid en onderhoudbaarheid?

### Huidige pipeline (YOLO + MediaPipe)

De huidige pipeline bestaat uit twee modellen: YOLO voor person detection en MediaPipe voor standing detection. Deze modellen moeten op elkaar aangesloten worden, wat zorgt voor extra complexiteit in de code.

Daarnaast moeten beide modellen apart worden beheerd, geconfigureerd en mogelijk geoptimaliseerd. Dit maakt het systeem lastiger te onderhouden en uit te breiden.

Een voordeel van deze aanpak is dat beide modellen gespecialiseerd zijn in hun taak. YOLO is sterk in detectie en MediaPipe is goed in pose estimation, wat kan zorgen voor stabiele resultaten.

### One-model pipeline (pose model)

In een one-model pipeline wordt het pose model gebruikt voor zowel person detection als standing detection. Hierdoor wordt de pipeline simpeler, omdat er minder losse onderdelen zijn.

De integratie is makkelijker, omdat alle informatie uit één model komt. Dit maakt de code overzichtelijker en kan het onderhoud eenvoudiger maken.

Een nadeel is dat één model beide taken moet uitvoeren, wat mogelijk minder goed werkt dan twee gespecialiseerde modellen. Ook kan de performance anders uitvallen, omdat het model meer moet doen per inference.

### Praktisch

Met tests is voor onze situatie bewezen dat de one-model pipeline iets sneller is dan de huidige pipeline met twee modellen.

De huidige pipeline (YOLO + MediaPipe) had een gemiddelde van ongeveer 144 ms per frame (±6.9 FPS). De one-model pipeline met een pose model had een gemiddelde van ongeveer 126 ms per frame (±7.9 FPS).

Dit betekent dat de one-model pipeline ongeveer 12,5% sneller is dan de huidige pipeline.

(tests zijn uitgevoerd op CPU en kunnen andere uitkomsten geven op andere devices).

code is te vinden in [1-model-test-code](tests\pose_pipeline\test_pose_1model.py)
en in [2-model-test-code](tests\pose_pipeline\test_pose_2model.py)

### Verklaring

Dit verschil komt vooral doordat MediaPipe relatief licht is in vergelijking met YOLO. In de huidige pipeline wordt een zware detectiestap (YOLO) gecombineerd met een lichtere pose-stap (MediaPipe).

Het pose model combineert deze twee stappen in één model, maar is zelf ook zwaarder dan alleen detectie. Daardoor wordt de totale inference tijd wel lager, maar niet extreem veel lager.

### Conclusie

De one-model pipeline is iets sneller dan de huidige pipeline, met een verschil van ongeveer 12,5%.

Op basis van deze resultaten lijkt een pipeline met alleen YOLO-pose een betere basis om verder op door te bouwen. De latency is lager en de pipeline is simpeler, maar de performance moet nog verder getest worden op de Raspberry Pi 5 zelf.

## Welke pipeline is het meest geschikt om verder op door te bouwen?

Op basis van het onderzoek zijn er twee mogelijke aanpakken:

- 2-model pipeline: YOLO voor person detection + MediaPipe voor standing detection  
- 1-model pipeline: één pose model voor zowel person detection als standing detection  

Uit de tests blijkt dat de 1-model pipeline technisch werkt. Het pose model geeft zowel bounding boxes als keypoints terug, waardoor hetzelfde model gebruikt kan worden voor person extraction en standing detection.

Daarnaast was de 1-model pipeline in de test ongeveer 12,5% sneller dan de 2-model pipeline. Dit komt doordat beide taken in één inference worden uitgevoerd, in plaats van twee losse modelstappen per frame.

Daarom is de 1-model pipeline de betere keuze om verder op door te bouwen. Deze aanpak gebruikt minder losse onderdelen, heeft een lagere latency en maakt de pipeline simpeler om te onderhouden.

Omdat het doel is om zo dicht mogelijk bij realtime performance te komen op de CPU van een Raspberry Pi 5, is het belangrijk om het aantal inferencestappen per frame zo laag mogelijk te houden. De 1-model pipeline past hier beter bij dan de 2-model pipeline.

De beste aanpak is dus:

- één pose model gebruiken voor zowel person detection als standing detection
- de pipeline zo licht mogelijk houden
- verder testen op de Raspberry Pi 5 zelf

De 2-model pipeline werkt, maar is minder efficiënt doordat er twee aparte modellen per frame moeten draaien. Daarom is deze aanpak minder geschikt om verder op door te bouwen.

## sources

een paar belangrijke sources voor deze learning story

- [yolo-ultralytics-26](https://docs.ultralytics.com/models/yolo26/#pose-coco)
- [yolo-ultralytics-11](https://docs.ultralytics.com/models/yolo11/#performance-metrics)
- [mediapipe-pose-estimation](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [chatgpt](https://chatgpt.com)