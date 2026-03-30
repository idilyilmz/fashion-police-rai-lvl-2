# Dataset Creation Run Folders

Ik had een centrale plek nodig waar de foto's die wij gaan gebruiken voor de dataset creatie terecht komen.  

Ik heb besloten om dit te doen in een nieuwe folder, de **dataset_creation_runs** folder. Binnen deze folder komen de folders van de opnames(runs) die we doen. Deze foto's worden ook gegroepeerd binnen folders met de volgende naamgeving: **dataset_creation_run_{datum} - {tijd}**.

De foto's of video's die handmatig geüpload zijn worden opgeslagen in de folder **dataset_creation_runs/manually_processed_frames**

## Folder Structuur

```text
dataset_creation_runs/
├── dataset_creation_run_2026-03-30 - 12-00-00/
│   ├── Live Video - 2026-03-30 - 12-00-00
│   ├── Live Video - 2026-03-30 - 12-00-02
│   └── ...
├── dataset_creation_run_2026-03-31 - 15-30-00/
│   ├── Live Video - 2026-03-31 - 15-30-00
│   ├── Live Video - 2026-03-31 - 15-30-02
│   └── ...
├── manually_processed_frames/
│   ├── original_frame_name_blurred.png
│   ├── original_frame_name_2_blurred.png
│   └── ...
└── ...
```
