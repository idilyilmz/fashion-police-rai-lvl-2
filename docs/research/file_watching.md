## file watching
In dit onderzoek keken we naar file watching: wat het is, wat je ermee kunt in een AI-pipeline en waar je op moet letten.

### methode
We hebben kort gekeken naar documentatie van `watchdog` (Python) en `inotify` (Linux), en daarna vertaald wat dat betekent voor ons project.

### bevindingen
File watching betekent dat software een map in de gaten houdt en reageert op events zoals `created`, `modified` en `moved`.

Toepassingen binnen dit project:
- Workflows automatisch starten zodra nieuwe data binnenkomt.
- Minder handmatig werk, omdat je niet steeds zelf hoeft te starten.
- Snel reageren op nieuwe input voor inference, validatie en logging.
- Beter overzicht van wat er door de pipeline gaat.

Technische basis:
- In Python is `watchdog` een handige library om filesystem-events op te vangen.
- Op Linux (zoals Raspberry Pi) gebeurt dit efficiënt via `inotify`.

### conclusie
File watching werkt goed voor event-driven verwerking. Alleen het detecteren van events is niet genoeg: je hebt ook filtering, stabiliteitscontrole en logging nodig om het in de praktijk betrouwbaar te maken.
## bronnen
https://python-watchdog.readthedocs.io/en/stable/api.html#module-watchdog.events 
https://pypi.org/project/watchdog/
https://man7.org/linux/man-pages/man7/inotify.7.html 

