# Modelvalidatie

Auteur: Idil Yilmaz

## 1. Aanleiding en context

### 1.1 Waarom dit onderwerp?

### 1.2 Context van het project

### 1.3 Huidige situatie van de CI/CD-pipeline

### 1.4 Probleemstelling

## 2. Onderzoeksvraag en deelvragen

### Hoofdvraag / onderzoeksvraag

Hoe kan de kwaliteit van segmentatiemodellen in het fashion-police project automatisch worden gevalideerd in de GitLab CI/CD-pipeline.

### Deelvragen

*Analyse*

1. Wat is het fashion-police project?
2. Wat zijn segmentatiemodellen?
3. Wat is een CI/CD-pipeline?

*Advies*

4. Welk segmentatiemodel past het best bij het fashion-police project?

*Ontwerpen*

5. Hoe ziet een automatische validatiestap in de GitLab CI/CD-pipeline eruit?

*Realiseren*

6. Voldoet het huidige segmentatiemodel aan de vastgestelde kwaliteitseis?

## 3. Het fashion-police project 

### 3.1 Lectoraten en studiocontext 

Het fashion-police project is een groepsopdracht binnen de studio Responsible AI (HBO-ICT, HvA). Deze opdracht komt voort uit een samenwerking tussen twee HvA-lectoraten: Responsible IT en Fashion Research & Technology.

*Responsible IT* onderzoekt hoe digitale technologie op een verantwoorde en ethische bewuste manier ontwikkeld kan worden. *Fashion Research & Technologie* zich richt op de rol van data en technologie in de modeketen.

Yuri Westplat is een designer en onderzoeker bij Responsible IT en treedt op als opdrachtgever. 

### 3.2 Aanleiding

Er zijn veel meer AI-surveillancesystemen in openbare ruimtes. 
De aanleiding ligt precies hierin. 
Zulke systemen analyseren camerabeelden live en delen mensen automatisch in categorieën. 
Denk bijvoorbeeld aan gezichtsherkenning of gedragsanalyse. 
Dit zijn systemen die weinig menselijk ingrijpen vereisen en toezicht automatiseren. Hierdoor zijn ze aantrekkelijk voor overheden en bedrijven. 
Daarnaast is het vaak onduidelijk voor buitenstaanders welke aannames, fouten en vooroordelen er in deze modellen meespelen.

Het lectoraat Responsible IT ziet dit als een maatschappelijk vraagstuk dat om kritische reflectie vraagt. 
Niet alleen in theorie maar juist via praktische ervaring met de technologie zelf. 

Methodologisch volgt het project het principe van Critical Making. 
Dit betekent dat problematische technologie nagebouwd wordt om de verborgen aannames aan het licht te brengen. 
Daarnaast wordt in iedere iteratie getest met de doelgroep jongeren tot 23 jaar. 

### 3.3 Opdracht

De opdracht luidt: ontwerp en bouw een AI-installatie die HvA-studenten classificeert op basis van hun kledingkeuze. 
De uitdaging is om op basis van gedetecteerde kledingstukken te voorspellen van welke opleiding een student afkomstig is.

Er wordt verwacht dat de resulterende installatie interactief is. 
Daarnaast zal het survaillancesysteem op een speelse wijze inzichtelijk gemaakt moeten worden. 
Bezoekers moeten ervaren hoe data, modellen en ontwerpkeuze samen bepalen hoe mensen ongevraagd worden geclassificeerd en beoordeeld.

Het doel is niet een zo precies mogelijke voorspelling. 
Maar juist een zichtbare demonstratie van hoe subjectieve aannames in technische systemen worden gepresenteerd als objectieve feiten.

### 3.4 Technische invulling

De applicatie bestaat uit een backend die een getraind segmentatiemodel laadt en beschikbaar stelt aan een eenvoudige frontend. 
Wanneer een bezoeker voor de installatie staat, wordt een beeld vanuit een camera doorgestuurd naar het model. 
Het model bepaalt per pixel tot welke kledingklasse die behoort, en geeft het resultaat terug als een gekleurd masker over de oorspronkelijke afbeelding. 
Op die manier ziet de bezoeker letterlijk hoe het systeem zijn of haar kleding "leest". 
Het project bevat daarnaast functionaliteit om gezichten te vervagen voordat beelden worden getoond, om de privacy van bezoekers te beschermen.

Het segmentatiemodel zelf is een DeepLabV3-architectuur, getraind op negen vooraf gedefinieerde kledingklassen. 
De kwaliteit van dat model bepaalt direct hoe geloofwaardig de installatie overkomt: wanneer het masker grove fouten bevat, wordt de demonstratie van automatische classificatie ondergraven. 
Dit maakt modelkwaliteit niet alleen een technisch, maar ook een inhoudelijk vraagstuk binnen het project.

## 4. Segmentatiemodellen

### 4.1 Wat is beeldsegmentatie?

Wanneer we het over beeldsegmentatie hebben, hebben we het over een vorn van computer vision (CV) waarbij een afbeelding wordt opgedeeld in betekenisvolle regio's. Dat is niet zo bij classificatie, hierbij wordt één label aan een hele afbeelding gegeven. Ook bij object detectie, waarbij objecten wordt omsloten met een bounding box, kent segmentatie aan iedere afzonderlijke pixel een klasse toe. Het resultaat hiervan is een masker dat exact aangeeft welke pixels tot welk object of welke categorie behoren.

https://learnopencv.com/intersection-over-union-iou-in-object-detection-and-segmentation/#IoU-in-Image-Segmentattion

Daarnaast kan segmentatie onderscheidt worden binnen drie varianten:
- Semantische segmentatie: Hierin wordt elke pixel toegewezen aan een klasse, zonder onderscheid te maken tussen meerdere objecten van dezelfde klasse. 
- Instance segmentatie: Hier wordt de onderscheid wel gemaakt, hij kan bijvoorbeeld twee aparte truien naast elkaar herkennen als twee verschillende instanties. 
- Panoptic segmentatie: Hierin wordt *semantische* en *instance segmentatie* gecombineerd: elk pixel krijgt zowel een klasse, als waar van toepassing een instance-identiteit.

https://www.jeremyjordan.me/evaluating-image-segmentation-models/

Voor het fashion-police project is *semantische segmentatie* de meest logische variant. De uiteindelijke installatie zal kledingkeuzes per persoon koppelen aan een opleiding, dit lijkt in dat geval op *instance segmentation*. Maar het scheiden van personen wordt al eerder in de pipeline opgelost door een pose-model, dat personen detecteert en uitsnijdt voordat het beeld bij het segmentatiemodel komt. 

Per uitgesneden persoon hoeft het segmentatiemodel daarmee alleen vast te stellen welke kledingklasse zichtbaar zijn, niet hoeveel exemplaren van dezelde klasse er aanwezig zijn. Semantische segmentatie is voor die taak voldoende en bovendien rekenkundig lichter dan instance segmentatie. Dat is van belang voor de Raspberry Pi-deployment. 

### 4.2 Kwaliteit meten: gangbare metrics

### 4.3 Architecturen voor semantische segmentatie

#### 4.3.1 DeepLabV3

#### 4.3.2 U-Net

#### 4.3.3 SegFormer

### 4.4 Relevantie voor dit onderzoek

## 5. CI/CD-pipelines (deelvraag 3 - analyseren)

## 6. Advies: keuze van het segmentatiemodel (deelvraag 4 - adviseren)

## 7. Ontwerp: automatische validatieschap (deelvraag 5 - ontwerpen)

## 8. Realisatie en resultaten (deelvraag 6 - realiseren)

## 9. Koppeling met BoKSA-leeruitkomsten

| Deelvraag | Leeruitkomst |
|-----------|--------------|
| 1, 2, 3   | Analyseren   |
| 4         | Adviseren    |
| 5         | Ontwerpen    |
| 6         | Realiseren   |
