# Technische Flow

## Modellen

- Yunet Face Recognition
- Yolo Segmentation
- Yolo Pose

## Flow Gevisualiseerd

### User flow (Classificatie flow)

Gezichten worden vooraf aan het maken van een foto gedetecteerd door Yunet en direct gecensored. Als de gebruiker een foto maakt gaat deze door een Yolo segmentation model en wordt vervolgens door een classificatie model gehaald.

```mermaid
flowchart LR
	Camera[Camera feed]
	Camera --> Yunet["Yunet Face recognition<br/>(face_blur)"]
	Yunet --> Capture[Capture image]
	Capture --> Yolo[Yolo Segmentation]
	Yolo --> Class["Classification model<br/>(name to be filled later)"]
```

## Dataset Creation Flow

De dataset creation flow begint bij een live camera feed. Ook bij deze worden de gezichten direct gecensored door Yunet. Hierna worden op alle personen in de camera feed een bounding box geplaatst door Yolo Pose. In deze bounding box wordt gedetecteerd of iemand staat. Als dat zo is wordt er een foto gemaakt en opslagen.

```mermaid
flowchart LR
 	Camera[Camera feed]
 	Camera --> Yunet["Yunet Face recognition<br/>(face_blur)"]
 	Yunet --> YoloBBox["YOLO Pose<br/>(Bounding Box)"]
 	YoloBBox --> YoloStand["YOLO Pose<br/>(Standing Detection)"]
	YoloStand --> Capture["Capture picture<br/>(bounding box only)"]
```
