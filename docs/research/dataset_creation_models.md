# dataset creatie met een efficientere pipeline

## context

Binnen de huidige pipeline wordt YOLO gebruikt voor person extraction en MediaPipe voor standing detection. Dit werkt, maar zorgt er wel voor dat de pipeline uit meerdere modellen bestaat. Daardoor wordt het systeem complexer en mogelijk minder efficiënt.

Omdat person extraction en pose-informatie allebei nodig zijn, is het interessant om te onderzoeken of deze functies gecombineerd kunnen worden in 1 model. Een aanpak met maar 1 model kan de pipeline simpeler maken en mogelijk ook voordelen geven in snelheid, integratie en onderhoud.

ik wil gaan onderzoeken wat de meest efficiente pipeline is voor dataset creatie wat kan runnen op een raspberry pi cpu zonder teveel stutter.

## Onderzoeksvraag

Kan de huidige YOLO detectie + MediaPipe pose pipeline vervangen worden door één pose-model, zonder dat functionaliteit verlies?

## Deelvragen

- Welke taken voert de huidige pipeline uit?
- Kan een pose-model zowel person extraction als standing detection uitvoeren?
- Wat zijn de verschillen tussen de huidige pipeline en een pipeline met maar 1 model in complexiteit, snelheid en onderhoudbaarheid?
- Welke aanpak is het beste om verder op door te bouwen?

## sources

een paar belangrijke sources voor deze learning story

- [yolo-ultralytics-26](https://docs.ultralytics.com/models/yolo26/#pose-coco)
- [yolo-ultralytics-11](https://docs.ultralytics.com/models/yolo11/#performance-metrics)
- [mediapipe-pose-estimation](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
