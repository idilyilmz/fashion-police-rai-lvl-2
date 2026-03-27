# Raspberry Pi

## OS

Aangezien wij geen speciale requirements hebben voorde OS van de Pi, is gekozen voor de standaard Raspberry Pi OS.

## Toegang tot de Pi

Toegang tot de Pi wordt gedaan met SSH.

Stappen om in te loggen:

1. Zorg dat je op hetzelfde netwerk zit als de Pi
2. ssh police@Police.local
3. Enter password
4. scp -r ./studio-rai-group-project-HX1R police@Police:~/Documents

## Zet het project op de Pi

1. cd naar de folder waar de repo in staat
2. robocopy studio-rai-group-project-HX1R temp_copy /E `/XD .venv __pycache__ dataset .gitlab .pytest_cache .git docs retrospective experiments checkpoints` (Als er een nieuwe versie van de modellen is, haal dan checkpoints weg uit de command, dan wordt deze ook overgezet.)
3. scp -r temp_copy/* police@Police:~/Documents/Fashion_Police (Check of alles wat je niet wilt overzetten niet in de temp_copy folder zit voor je deze command runt)
4. Vul het wachtwoord in

## Draai het project op de Pi

1. cd Documents/Fashion_Police
2. source .venv/bin/activate
3. python3 {de file die je wilt testen}

## Pi gebruiken op school

De Pi is momenteel verbonden met een mobiele hotspot. Dit is hoe wij de komende tijd verbinden en developen met de Pi.
