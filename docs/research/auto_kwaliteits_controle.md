# Learning Story: Automatische kwaliteitscontroles voor het fashion-police systeem

**Sprint**: 2

**Auteur**: Idil Yilmaz

**Gekoppelde user story**: Als gebruiker wil ik dat nieuwe wijzigingen automatisch worden gecontroleerd op correcte werking, zodat ik erop kan vertrouwen dat het systeem blijft werken na updates.

## Beschrijving

In deze learning story onderzoek ik welke onderdelen van ons systeem minimaal automatisch gecontroleerd moeten worden en hoe dat het beste ingericht kan worden.

Ik kijk naar het verschil tussen smoke tests (imports), unit tests en integratietests (model output shape, API response). En welke aanpak passend is voor ons project. 

Daarnaast ontwerp ik een CI-pipeline die deze controles automatisch uitvoert bij elke codewijziging.

### Het doel

Het doel is een testontwerp dat de meest kritieke functionaliteit dekt zonder het development-proces onnodig te vertagen.

## Analyse: Wat moet minimaal gecontroleerd worden?

Vanuit eerdere sprints zijn er een aantal bugs geweest die pas laat ontdekt werden:

- Het verkeerde model werd geladen (`gender_model` i.p.v. het segmentatiemodel)
- CUDA OOM-errors op de Jetson doordat de device-instelling uit de config werd genegeerd.
- Import-fouten door ontbrekende of verkeerd geïnstalleerde packages.
- Het `predict` endpoint crashte omdat de output van DeepLabV3 een dictionary is (`{"out": tensor}`) in plaats van een kale tensor. 
  - De code deed `output.argmax(dim=1)` direct op de dict, wat een `AttributeError` gaf. 
  - Dit werd pas ontdekt toen de integratietest voor `/predict` werd geschreven. Precies het soort bug dat automatische tests vroegtijdig blootleggen.

Deze bugs hadden eerder ontdekt kunnen worden met automatische tests. Op basis daarvan stel ik vast dat de volgende drie gebieden minimaal gedekt moeten worden:

1. **Imports**: alle kritieke packages moeten zonder fouten importeerbaar zijn.
2. **Model laden**: het juiste model (DeepLabV3, 9 klassen) moet correct laden en op de CPU draaien.
3. **API**: Het `/predict` endpoint moet een geldig antwoord geven.

## Adviseren: welke aanpak en waarom?

### **Testframework**: pytest vs unittest

|  | pytest | unittest |
| -- | -- | -- |
| syntax | kort, gewone functies | klassen verplicht, meer bollerplate |
| output | duidelijk, kleurgecodeerd | minder leesbaar |
| plugins | veel beschikbaar (bijv. `pytest-cov`) | beperkt |
| gebruik in project | al aanwezig in `pyproject.toml` | niet aanwezig |

### **Keuze**: pytest. 

We gebruiken dit al in het project en de syntax is eenvoudiger te lezen tijdens een code review. 

### Testniveaus:

Smoke vs unit bs integratie

| type | wat het test | snelheid | wanneer gebruiken |
| -- | -- | -- | -- | 
| smoke test | kan het systeem opstarten? | zeer snel | altijd, als eerste check |
| unit test | werkt één functie correct? | snel | voor kritieke logica |
| integratietest | werken onderdelen samen? | langzamer | voor API endpoints |

### Keuze

Ik gebruik een combinatie van smoke tests (imports) en lichtgewichte integratietests (model output shape, API response). Volledige end-to-end tests met echte afbeeldingen sla ik over in CI - die zijn te langzaam en vereisen een GPU of een echte checkpoint. 

### CI: lokaal draaien vs GitLab CI

We gebruiken al GitLab CI voor de MkDocs deployment. De tests kunnen in dezelfde pipeline als aparte `test` stage worden toegevoegd, zodat ze bij elke merge request (MR) automatisch draaien. 

- Voordeel: het team ziet direct in GitLab of een MR slaagt of faalt, zonder lokaal te hoeven testen.
- Alternatief overwogen: pre-commit hooks lokaal. 
- Nadeel: werkt alleen als iedereen ze installeert. Dat is gegarandeerd bij een team. GitLab CI is centraal en niet te omzeilen.

## Ontwerp: structuur van de testopzet

### Dataflow

```
Codewijziging gepusht naar GitLab
        ↓
GitLab CI triggert pipeline
        ↓
Stage 1: test
  ├── pip install pytest
  ├── pytest tests/test_imports.py   → smoke: packages aanwezig?
  ├── pytest tests/test_model.py     → juiste model, 9 klassen, CPU-compatibel?
  └── pytest tests/test_api.py       → endpoint bereikbaar, JSON response?
        ↓
Slaagt alles? → Stage 2: deploy (MkDocs)
Faalt er één?  → Pipeline stopt, fout zichtbaar in GitLab MR
```

### Testdekking per functionaliteit

| Functionaliteit | Testbestand | Wat wordt gecheckt |
| --- | --- | --- |
| package imports | `test_imports.py`| fastapi, torch, torchvision, cv2, albumentations |
| model architectuur | `test_model.py` | DeepLabV3, 9 output channels, draait op CPU |
| API endpoint | `test_api.py` | `/health` geeft 200, `/predict` geeft JSON |

### Pipeline structuur (`.gitlab-ci.yml`)

```
stages: [test, deploy]

test:
  - draait bij elke MR en bij push naar main
  - gebruikt python:3.11-slim image
  - installeert dependencies via requirements.txt + pytest

deploy (pages):
  - draait alleen op main branch
  - ongewijzigd t.o.v. huidige configuratie
```

## Realiseren: implementatie en resultaten

### Wat is er gebouwd

De testopzet en CI-pipeline zijn volledig werkend geïmplementeerd. De drie testbestanden dekken de functionaliteiten zoals beschreven in het ontwerp:

- **`test_imports.py`** — smoke tests: controleert of alle kritieke packages importeerbaar zijn.
- **`test_model.py`** — controleert dat het model 9 output klassen heeft en op CPU draait.
- **`test_api.py`** — integratietests voor `/health` en `/predict` met een gemockt model.

### Mocking van het model in tests

Omdat de CI-runner geen GPU of checkpoint-bestand heeft, wordt het model gemockt met `unittest.mock.patch`. Hierbij worden drie dingen gepatcht:

- `main.load_model` — zodat de app niet probeert een echt checkpoint te laden.
- `src.model.segmentation.predictor._model` — zodat de `predict()` functie een nep-model vindt in plaats van `None`.
- `src.model.segmentation.predictor._device` — zodat tensors op CPU blijven.

Dit was niet triviaal: de eerste poging patchte alleen `load_model`, maar de `predict()` functie gebruikt een eigen module-level `_model` variabele. Pas na het tracen van de volledige traceback werd duidelijk dat beide gepatcht moesten worden.

### Bug gevonden tijdens het testen

Tijdens het schrijven van de `/predict` integratietest werd een bug ontdekt in `predictor.py`. DeepLabV3 geeft een dictionary terug (`{"out": tensor}`), maar de code deed direct `output.argmax(dim=1)` op die dictionary. De fix was één regel:

```python
# voor de fix
output = _model(tensor)

# na de fix
output = _model(tensor)["out"]
```

Dit is een concreet voorbeeld van hoe het schrijven van tests niet alleen kwaliteit bewaakt, maar ook bestaande fouten blootlegt.

### CI-pipeline resultaat

De pipeline in `.gitlab-ci.yml` draait automatisch bij elke push. De `test` stage moet slagen voordat de `deploy` stage (MkDocs) wordt uitgevoerd. Bij een falende test stopt de pipeline en is de fout direct zichtbaar in GitLab.

## Bronnen

#### 1. Pytest documentatie

https://docs.pytest.org/

- Pytest laat je tests schrijven als gewone functies met `assert` statements, zonder verplichte klassen zoals bij `unittest`. 
  - Dat maakt tests leesbaarder en sneller te schrijven.
- Pytest ondersteunt zowel unit tests, integratietests als functionele tests en biedt features zoals parametrized testing en fixtures.
- Fixtures zorgen ervoor dat test-setup (zoals mocking of database-connecties) herbruikbaar en modulair is, met configureerbare scopes (function, module, session).
- Relevant voor dit project: we gebruiken een `@pytest.fixture` om de FastAPI `TestClient` aan te maken met een gemockt model. Dat is precies hoe fixtures bedoeld zijn.

#### 2. FastAPI TestClient

https://fastapi.tiangolo.com/tutorial/testing/

- De `TestClient` is gebaseerd op HTTPX en maakt het mogelijk om endpoints te testen zonder een live server op te starten.
- Doordat de TestClient direct met de applicatiecode communiceert, zijn tests sneller en betrouwbaarder, wat ze ideaal maakt voor CI-pipelines.
- De workflow is: maak een `TestClient` aan met de FastAPI app, schrijf functies die beginnen met `test_`, en gebruik standaard de `assert` statements.
- Relevant voor dit project: we testen `/health` en `/predict` met `TestClient` zonder dat uvicorn draait.

#### 3. GitLab CI Stages

https://docs.gitlab.com/ee/ci/yaml/#stages

- Stages zijn sequentiële fasen die gerelateerde jobs groeperen. Alle jobs binnen een stage draaien parallel, de volgende stage start pas als alle jobs in de vorige stage geslaagd zijn.
- Een best practice is om snellere jobs eerst te draaien zodat fouten vroeg worden gevonden (fail-fast). Als een job faalt, draait de rest van de pipeline niet meer.
- Voor eenvoudige projecten is een basic pipeline (build -> test -> deploy) voldoende. Complexere projecten kunnen het `needs` keyword gebruiken voor parallelle uitvoering.
- Relevant voor dit project: Onze pipeline heeft twee stages (`test`-> `deploy`). De test-stage moet slagen voordat MkDocs wordt gedeployed.

#### 4. BoKSA AI Engineer - Adviseren

https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/advice/adviseren-ai-oplossing/

#### 5. BoKSA AI Engineer - Design principles

https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/design/design-principles/

## Beslissingen 

| Beslissing | Keuze | Reden |
| -- | -- | -- |
| testframework | pytest | al aanwezig, simplere syntax |
| CI platform | GitLab CI | centraal, niet te omzeilen |
| testniveau | smoke + lichte integratie | snel genoeg voor CI, dekt bekende bugs |
| GPU/checkpoint in CI | niet | te zwaar voor CI runner, CPU-only tests volstaan |