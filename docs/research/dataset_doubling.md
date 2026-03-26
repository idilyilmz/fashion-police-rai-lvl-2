# dataset frame doubles

## Probleem

Bij het creëren van de dataset kan het voorkomen dat personen voor een langere tijd in beeld blijven en daardoor meerdere keren worden opgeslagen.
Omdat de data afkomstig is uit opeenvolgende videoframes, kunnen er in korte tijd veel vrijwel identieke samples van dezelfde persoon worden gegenereerd.

Dit zorgt ervoor dat bepaalde personen en hun kleding onevenredig vaak in de dataset voorkomen.
Hierdoor ontstaat een imbalance in de dataset, waarbij specifieke kledingcombinaties oververtegenwoordigd raken ten opzichte van andere variaties.

Door deze imbalance kan het model biased worden en te sterk leren op herhaalde voorbeelden in plaats van op algemene patronen.
Dit kan uiteindelijk leiden tot slechtere prestaties bij nieuwe, onbekende data, omdat het model minder goed generaliseert.

## filtering opties

### filter op tijd

door maximaal 1 keer per X aantal seconden of minuten een foto op te slaan kan het grootste gedeelte van de dubbele personen uit de dataset gefilterd worden.

#### voordelen

- simpel te integreren in de pipeline
- heel erg lage performance impact (geen inference of cpu rekenwerk)

#### nadelen

- filtert geen personen die langer dan X aantal tijd blijft staan voor de camera
- filtert veel nieuwe personen ook uit de dataset

### filter met tracking

door elk persoon in een filmpje een uniek ID te geven zorg je ervoor dat er geen fotos in de dataset komen van personen met hetzelfe ID.

#### voordelen

- hoge nauwkeurigheid in onderscheid tussen personen
- werkt goed in een pipeline die met videobeeld werkt

#### nadelen

- moeilijker om te implementeren in de pipeline
- meer performance impact door gebruik van een tracking model

### feature based filtering

door een combinatie van tijd en kenmerken van kleding te gebruiken kan de dataset dubbele personen filteren

#### voordelen

- werkt zonder tracking
- kan over langere tijd zorgen dat dezelfde personen op 1 dag gefilterd worden

#### nadelen

- extra complex
- moeilijk betrouwbaar te krijgen
- zwaar voor performance

## beste oplossing

De beste oplossing binnen deze pipeline is een combinatie van tracking met een tijd-gebaseerde limiter.

Tracking zorgt ervoor dat dezelfde persoon over meerdere frames herkend kan worden door middel van een uniek ID.
Hierdoor kan het model bepalen welke samples bij dezelfde persoon horen, in plaats van aannames te maken op basis van tijd alleen. Dit voorkomt dat verschillende personen onterecht gefilterd worden.

Door een tijd-gebaseerde limiter toe te voegen (bijvoorbeeld maximaal 1 sample per persoon per X seconden), wordt het aantal opgeslagen samples per persoon verder beperkt zonder belangrijke variatie te verliezen.
Dit zorgt ervoor dat een persoon die langere tijd in beeld blijft niet tientallen of honderden keren in de dataset terechtkomt.

Deze combinatie kan een goede balans geven en werken met bijvoorbeeld yolo, wat nu al in de pipeline moet runnen voor cropping van personen. 
Tracking zorgt voor betrouwbare identificatie van personen, terwijl de tijdslimiet voorkomt dat er alsnog te veel vergelijkbare samples worden opgeslagen. 
In vergelijking met feature-based filtering is deze aanpak minder complex en beter afgestemd op een video-gebaseerde pipeline.
