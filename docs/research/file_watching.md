## file watching
Voor deze learning story is onderzocht hoe file watching in Python werkt en hoe dit gebruikt kan worden om een integratie-pipeline automatisch te starten wanneer nieuwe bestanden in een map worden geplaatst. File watching houdt in dat een programma continu een map monitort en reageert op veranderingen, zoals het aanmaken, aanpassen of verplaatsen van bestanden.

In Python is de library `watchdog` hiervoor een veelgebruikte oplossing. Deze library maakt het mogelijk om filesystem-events zoals `created`, `modified`, `deleted` en `moved` op te vangen. Op een Raspberry Pi, die draait op Linux, wordt dit meestal ondersteund door `inotify`, een systeemmechanisme dat veranderingen in bestanden en mappen efficiënt kan detecteren.

Tijdens het onderzoek bleek dat file watching technisch goed toepasbaar is binnen het project, maar dat er ook belangrijke aandachtspunten zijn. Een van de grootste risico’s is dat een bestand al wordt gedetecteerd terwijl het nog niet volledig is geschreven. Wanneer de pipeline dan direct start, kan dit leiden tot fouten of onvolledige verwerking. Daarom is het belangrijk om eerst te controleren of een bestand stabiel is, bijvoorbeeld door tijdelijk te wachten of te controleren of de bestandsgrootte niet meer verandert.

Daarnaast kunnen file watchers meerdere events genereren voor één bestand, waardoor dubbele triggers kunnen ontstaan. Om dit te voorkomen zijn extra maatregelen nodig, zoals filtering, debouncing en logging. Ook is onderzocht dat de watcher het beste als achtergrondproces op de Raspberry Pi kan draaien, zodat het systeem automatisch actief blijft zonder handmatige start.
## bronnen
https://python-watchdog.readthedocs.io/en/stable/api.html#module-watchdog.events 
https://pypi.org/project/watchdog/
https://man7.org/linux/man-pages/man7/inotify.7.html 
