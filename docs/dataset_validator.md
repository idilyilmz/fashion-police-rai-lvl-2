# Dataset Validator

## Overzicht

De **Dataset Validator** controleert of een dataset correct gestructureerd is voordat een machine learning model wordt getraind.  
Het doel is om veelvoorkomende datasetproblemen vroegtijdig te detecteren zodat training niet crasht of verkeerde resultaten geeft.

De validator controleert onder andere:

- Of de datasetmap bestaat
- Of de vereiste klassemappen aanwezig zijn
- Of er afbeeldingen aanwezig zijn in elke klasse
- Of er minimaal voldoende afbeeldingen per klasse zijn
- Of er corrupte afbeeldingen aanwezig zijn

Als een van deze controles faalt, stopt het programma met een duidelijke foutmelding.

---

# Bestand

```
src/dataset_validator.py
```

---

# Functionaliteiten

De validator voert de volgende controles uit.

## 1. Dataset map controleren

Controleert of de opgegeven datasetmap bestaat.

Voorbeeld foutmelding:

```
Dataset map niet gevonden: data/gender_dataset
```

---

## 2. Klassemappen controleren

Controleert of alle vereiste klassemappen aanwezig zijn.

Voorbeeld structuur:

```
data/gender_dataset/
    male/
    female/
```

Als een klasse ontbreekt wordt een foutmelding gegeven.

---

## 3. Afbeeldingen controleren

Controleert of er afbeeldingen aanwezig zijn in elke klassemap.

Toegestane extensies:

```
.jpg
.jpeg
.png
```

---

## 4. Minimum aantal afbeeldingen

Om een model betrouwbaar te trainen moet elke klasse minimaal een bepaald aantal afbeeldingen bevatten.

In de code staat momenteel:

```
MIN_IMAGES_PER_CLASS = 100
```

Als een klasse minder afbeeldingen bevat stopt de validator.

---

## 5. Corrupte afbeeldingen detecteren

De validator probeert elke afbeelding te openen met Pillow.

Als een afbeelding beschadigd is of geen geldige afbeelding blijkt te zijn, wordt een foutmelding gegeven.

---

# Gebruik

De validator kan direct worden uitgevoerd of worden gebruikt binnen andere scripts.

---

## Direct uitvoeren

Run vanuit de project root:

```
python src/dataset_validator.py
```

Dit gebruikt standaard de volgende configuratie:

```
dataset_path="data/gender_dataset"
classes=["male", "female"]
```

---

## Gebruik in andere scripts

De validator kan ook worden geïmporteerd in andere Python scripts.

Voorbeeld:

```python
from dataset_validator import validate_dataset

validate_dataset(
    dataset_path="data/gender_dataset",
    classes=["male", "female"]
)
```

Dit wordt bijvoorbeeld gebruikt voordat een modeltraining start.

---

# Voorbeeld integratie in training

Bestand:

```
src/gender_model/train.py
```

Voorbeeld:

```python
from dataset_validator import validate_dataset

validate_dataset(
    dataset_path="data/gender_dataset",
    classes=["male", "female"]
)

train_model()
```

Hierdoor start training alleen als de dataset geldig is.

---

# Dataset structuur

De validator verwacht een datasetstructuur zoals:

```
data/gender_dataset/
    male/
        img1.jpg
        img2.jpg
    female/
        img3.jpg
        img4.jpg
```

Elke klasse heeft een eigen map met afbeeldingen.

---

# Configuratie

De validator kan eenvoudig worden gebruikt voor andere datasets door andere parameters mee te geven.

Voorbeeld:

```python
validate_dataset("data/animals", ["cat", "dog"])
```

Hierdoor wordt dezelfde validator gebruikt voor een andere classificatie dataset.

---

# Vereisten

De validator gebruikt de volgende Python libraries:

```
Pillow
pathlib
```

Installeer Pillow met:

```
pip install pillow
```

---

# Samenvatting

De Dataset Validator helpt om:

- dataset fouten vroeg te detecteren
- trainingsproblemen te voorkomen
- een betrouwbaardere ML pipeline te creëren

Door deze validator vóór training te gebruiken wordt de kwaliteit van het modeltrainingsproces verbeterd.