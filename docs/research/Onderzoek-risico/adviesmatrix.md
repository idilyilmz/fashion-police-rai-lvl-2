## Adviesmatrix

Deze matrix toont per risico welke mogelijke opties we hebben en waarom we voor bepaalde keuzes hebben gekozen. Voor elk risico laten we opties zien die onhaalbaar zijn, beperkt haalbaar, of volledig haalbaar.

| Risico | Mogelijke ontwerpkeuzes | Beste keuze voor onze app | Wat we concreet kunnen bouwen |
|---|---|---|---|
| Herkenbare gezichten op beelden | Volledige foto bewaren; Alles direct verwijderen; Face blur + crop; Gezichtsdetectie + crop | Face blur combineren met crop op het kledingdeel | Een preprocessing-stap die gezichten vervaagt en daarna alleen het kledingdeel doorstuurt naar het model |
| Te veel privé-informatie in één beeld | Hele foto analyseren; Handmatige selectie; Automatische crop; Segmentatie | Alleen het kledinggebied gebruiken | Een functie die het beeld automatisch uitsnijdt op basis van vastgestelde marges |
| Beeldverwerking te veel buiten de app | Alles naar externe API; Volledig lokaal in browser; Verwerking in eigen backend; Hybride oplossing | Zoveel mogelijk lokaal of binnen onze eigen backend verwerken | Een verwerkingsstap binnen onze eigen omgeving zodat ruwe beelden niet onnodig naar buiten gaan |
| De output voelt te stellig | Harde conclusie tonen; Disclaimer popup; Onzekerheid + uitleg; Alleen percentage tonen | Onzekerheid laten zien met extra uitleg | Een resultaatkaart met tekst als "inschatting" of "waarschijnlijk", plus uitleg over model-beperkingen |
| Gebruiker begrijpt niet wat er gebeurde | Geen uitleg; Korte tooltip; Visuele preview; Logfile exporteren | Duidelijke preview van de bewerking | Een scherm dat origineel, bewerkt beeld en resultaat naast elkaar toont |
| Model ziet te veel van persoon | Hele foto als input; Manueel croppen; Segmentatie + focus op kleding; Masking | Segmentatie op persoon en daarna kledinggericht werken | Een computer-vision stap die persoon detecteert en input beperkt tot relevant gebied |
| We willen verantwoording kunnen aantonen | Alleen eindresultaat; Alle logs exporteren; Tussenstappen zichtbaar + demo; Video pipeline | Bewerkte tussenstappen zichtbaar maken | Een demo-overzicht dat blur, crop en classificatie achter elkaar toont |

### Aanbeveling

Voor deze app is de beste route om te kiezen voor een beeldgerichte aanpak: eerst het gezicht vervagen of verwijderen, daarna alleen het relevante kledingdeel laten analyseren, en het resultaat duidelijk als inschatting tonen. Dat is technisch goed haalbaar en past het beste bij een verantwoorde versie van de app.

### Kort advies voor de bouw

Als we hier nog iets aan willen bouwen, dan heeft dit de meeste waarde:

- een face-blur stap in de upload- of verwerkingsflow;
- automatische crop of segmentatie op het kledingdeel;
- een duidelijk resultaatscherm met uitleg en onzekerheid;
- een preview van het bewerkte beeld naast het originele beeld;
- een simpele pipeline die laat zien hoe beeld > bewerking > model > resultaat loopt.

Daarmee kunnen we in de rest van het onderzoek ook een goed advies schrijven, omdat we per risico een concrete technische keuze hebben in plaats van alleen een algemene beschrijving.
