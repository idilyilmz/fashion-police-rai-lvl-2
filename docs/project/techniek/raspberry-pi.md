# Raspberry Pi

## OS

Aangezien wij geen speciale requirements hebben voorde OS van de Pi, is gekozen voor de standaard Raspberry Pi OS.

## Toegang tot de Pi

Toegang tot de Pi wordt gedaan met SSH.

Stappen om in te loggen:

1. Zorg dat je op hetzelfde netwerk zit als de Pi
2. `ssh police@Police.local`
3. Enter password

## Zet het project op de Pi

1. `cd` naar de folder waar de repo in staat
2. `robocopy studio-rai-group-project-HX1R Fashion_Police /E /XD .venv __pycache__ dataset .gitlab .pytest_cache .git docs retrospective experiments face_blur_test_images dataset_creation_runs checkpoints` (Als er een nieuwe versie van de modellen is, haal dan `checkpoints` weg uit de command, dan wordt deze ook overgezet.)
3. `scp -r Fashion_Police police@Police:~/Documents/` (Dit updatet de `Fashion_Police` folder op de Pi. Bestanden die al op de Pi staan maar niet in deze overdracht zitten, blijven gewoon veilig op de Pi staan en worden niet verwijderd)
4. Vul het wachtwoord in
5. Verwijder de tijdelijke `Fashion_Police` map lokaal weer.

## Draai het project op de Pi

1. `cd Documents/Fashion_Police`
2. `source .venv/bin/activate`
3. `python3 {de file die je wilt testen}`

## Startup script op de Pi

Voor het automatisch starten van de classification flow op de Pi is een `systemd` service aangemaakt op de Pi.

Daarbij is een service file gemaakt in `/etc/systemd/system/fashion-police.service`. In die service is ingesteld dat `startup.py` wordt gestart vanuit `~/Documents/Fashion_Police`, waarna `main.py` wordt opgestart.

Daarna is de service ingeschakeld met `sudo systemctl enable fashion-police.service` en direct getest met `sudo systemctl start fashion-police.service`. Op die manier is gecontroleerd of automatische opstart bij het aanzetten van de Pi werkt.

De service zorgt er dus voor dat het project automatisch opstart zodra de Pi aan gaat, zonder handmatige tussenkomst via een terminal.

Handige commando's:

1. `sudo systemctl status fashion-police.service` (Status van het startup script)
2. `sudo systemctl restart fashion-police.service` (Restart het startup script)
3. `curl http://localhost:8000/` (Check of de applicatie draait zonder GUI)

## Pi gebruiken op school

De Pi is momenteel verbonden met een mobiele hotspot. Dit is hoe wij de komende tijd verbinden en developen met de Pi.
