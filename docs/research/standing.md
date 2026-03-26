## Onderzoek: Staande personen automatisch filteren

Om alleen relevante data voor de dataset op te slaan, kan per videoframe eerst een **persoondetectie** worden uitgevoerd. Hiervoor kan een model zoals **YOLO** worden gebruikt om personen in beeld te herkennen.

Na de detectie wordt elke persoon apart **uitgesneden (cropped)**. Vervolgens wordt bepaald of deze persoon **staand** is. Dit kan worden gedaan door te kijken naar:
- de **verhouding van de bounding box** (hoogte ten opzichte van breedte);
- of met **pose estimation**, waarbij de houding van het lichaam wordt geanalyseerd.

Alleen personen die als **staand** worden herkend, worden opgeslagen in de dataset. Personen die zitten, liggen of onduidelijk in beeld zijn, worden genegeerd.

Deze aanpak zorgt ervoor dat de dataset:
- consistenter wordt;
- minder irrelevante data bevat;
- beter bruikbaar is voor verdere AI-verwerking, zoals classificatie of segmentatie.

## Beslissingen gedocumenteerd
Er is gekozen voor een aanpak waarbij eerst personen in een frame worden gedetecteerd en daarna wordt gecontroleerd of deze personen staand zijn. Alleen relevante personen worden opgeslagen om de dataset consistenter en bruikbaarder te maken.

## Eventuele alternatieven
Een alternatief is om alle personen op te slaan en later handmatig of in een aparte verwerkingsstap te filteren. Ook kan in plaats van pose estimation alleen gebruik worden gemaakt van de verhouding van de bounding box, maar dit is minder nauwkeurig.

## Bronnen 
Voor dit onderzoek zijn technieken bekeken zoals **object detection**, **cropping** en **pose estimation**. Geschikte voorbeelden hiervan zijn modellen zoals **YOLO** voor persoonsdetectie en **MediaPipe Pose** of **OpenPose** voor houdingsanalyse.
- Ultralytics YOLO Docs  
  https://docs.ultralytics.com/

- MediaPipe Pose Landmarker (Google AI)  
  https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

- MediaPipe Pose Landmarker for Web  
  https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js

- OpenPose GitHub  
  https://github.com/CMU-Perceptual-Computing-Lab/openpose

## Implementatie in dit project
De huidige implementatie gebruikt een lichte, realtime aanpak in de bestaande frame-pipeline:
- persoonsdetectie met OpenCV HOG person detector;
- classificatie als **staand** met pose keypoints (MediaPipe Pose) op gedetecteerde personen;
- fallback naar bounding box houding-heuristiek wanneer pose-landmarks niet betrouwbaar beschikbaar zijn;
- alleen frames met minimaal 1 staande persoon worden opgeslagen.

Integratiepunten:
- `src/model/face_blur/standing_filter.py` voor detectie + standing-check;
- `src/model/face_blur/face_blurrer.py` voor realtime webcam filtering;
- `src/model/face_blur/file_processor.py` voor filtering van video-samples.

Testscenario's zijn toegevoegd voor:
- standing;
- sitting;
- lying;
- empty frame.