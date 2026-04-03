# Learning Story: Automatische kwaliteitscontroles voor het fashion-police systeem

**Sprint**: 3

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

### Bronnen

#### 1. Pytest documentatie

https://docs.pytest.org/

#### 2. FastAPI TestClient

https://fastapi.tiangolo.com/tutorial/testing/

#### 3. GitLab CI Stages

https://docs.gitlab.com/ee/ci/yaml/#stages

#### 4. BoKSA AI Engineer - Adviseren

https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/advice/adviseren-ai-oplossing/

#### 5. BoKSA AI Engineer - Design principles

https://boksa.hbo-ict-hva.nl/profiles/ai-engineer/design/design-principles/

### Beslissingen 

| Beslissing | Keuze | Reden |
| -- | -- | -- |
| testframework | pytest | al aanwezig, simplere syntax |
| CI platform | GitLab CI | centraal, niet te omzeilen |
| testniveau | smoke + lichte integratie | snel genoeg voor CI, dekt bekende bugs |
| GPU/checkpoint in CI | niet | te zwaar voor CI runner, CPU-only tests volstaan |