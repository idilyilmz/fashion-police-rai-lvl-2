# Technische Overdracht: Studio RAI Group Project

**Project**: Person Clothing Segmentation & Detection System  
**Datum**: Mei 2026  

---

## Samenvatting

ML-systeem voor geautomatiseerde persoonsdetectie, kledingsegmentatie en datasetcreatie. 
Kernfocus: **reproduceerbaarheid**, **modulariteit** en **real-time processing**.

---

## Architectuur

```
Frontend (HTML/JS) → FastAPI Backend → Model Pipeline → Opslag
```

**Componenten**:
- **Frontend**: Segmentatie viewer, camera, mask editor, human correction UI
- **Backend API**: `/predict`, `/camera`, `/mask_edit`, `/human_correction`, `/work_direction`
- **Models**: DeepLabV3 (segmentatie), YOLO11 (persoon detectie), MediaPipe (gezicht/pose)
- **Services**: Watch service (auto-process), Camera thread (live stream), Tracking

---

## 10 Kernontwerp Keuzes

### 1. Modular Training (Shared Trainer)

**Bedoeling**: Centraal training loop (`trainer.py`) handelt epochs, logging, checkpointing, metrics. Elk model voorziet zelf `get_model()`, DataLoaders, loss function in eigen `train.py`. Voorkomt duplicatie en inconsistentie.

**Waarom**: Team werkt parallel: segmentatie-model, classification-model, pose-model. Gedeelde loop = single source of truth, minder bugs, consistent metreken.

**Toekomstige verbetering**: Multi-GPU training met `torch.distributed.launch`
- *Onderbouwing*: Huidge single-GPU = 24h+ training. 4 GPUs = 6h. Bij grotere datasets (2M+ images) essentieel. `torch.distributed` is industry standard.

---

### 2. Config-Driven Inference

**Bedoeling**: Inference setup in YAML (`inference_config.yaml`): checkpoint path, input_size, device (CPU/GPU). Eenmaal geladen bij FastAPI startup. Team kan checkpoint/device wisselen zonder rebuild.

**Waarom**: DevOps-vriendelijk. Development = CPU, Production = GPU, maar zelfde binary. Config tweaken is makkelijker dan code redeploy.

**Toekomstige verbetering**: Environment variables override van YAML defaults
- *Onderbouwing*: Docker containers prefer env vars (`SEGMENTATION_DEVICE=cuda` in docker-compose), niet hardcoded files. CI/CD automation wordt eenvoudiger.

---

### 3. Threading voor Camera

**Bedoeling**: Aparte achtergrond thread leest camera frames continu. FastAPI main thread leest via thread-safe lock (`RLock`). Beide kunnen parallel werken: live stream + dataset capture tegelijk.

**Waarom**: Camera USB lezen = 30-40ms blocking per frame. API moet responsive blijven voor capture endpoint. Threading decouples beide.

**Toekomstige verbetering**: Migreer naar `asyncio` + thread pool in plaats van raw threads
- *Onderbouwing*: FastAPI is async-first architecture. Raw threading complicates graceful shutdown (thread.join() debugging). AsyncIO + `run_in_executor` is schoner, beter integratie met FastAPI lifespan.

---

### 4. Experiment Tracking (Per-Run Directories)

**Bedoeling**: Auto-increment `run_001`, `run_002` etc. met config.yaml + metrics.json opgeslagen. Team kan exact reproduceren: `python train.py --config run_042/config.yaml`.

**Waarom**: ML is experimenteel. No complex database setup (YAML + JSON = plain text, git-friendly). Team kan snapshots vergelijken: "run_042 had lr=1e-3, accuracy=92.3%, run_043 had lr=5e-4, accuracy=93.1%".

**Toekomstige verbetering**: MLflow of Weights & Biases integration
- *Onderbouwing*: Huidge approach schaal tot ~100 runs. Straks 1000+ runs? W&B geeft web UI, automatic hyperparameter suggestions, team collaboration. Waard als dataset groeit.

---

### 5. DeepLabV3 Model

**Bedoeling**: Semantic segmentation (pixel-level output) met ResNet50 backbone + custom classification head. Model trained from scratch (geen ImageNet pretrain) voor clothing-specifieke features.

**Waarom**: Kleding vereist dense, pixelwise output. DeepLabV3 = proven SOTA. ResNet50 = efficiënt op CPU (~0.1-0.2s per image). From-scratch training = full control (ImageNet features kunnen misleidend voor kleding).

**Toekomstige verbetering**: SegFormer comparison met grotere datasets
- *Onderbouwing*: SegFormer (2021) = Transformer-based, modernere architecture. Beter met >100K beelden. Huidge dataset ~50K → DeepLabV3 volstaat. Bij 1M+ images, test SegFormer en benchmark.

---

### 6. Human-in-Loop Validation

**Bedoeling**: Geautomatiseerde pipeline: camera capture → auto-segment → human review → fallback blur → human_corrections/ folder. Humans detecteren model fouten, privacy safety net.

**Waarom**: Models maken fouten. Humans vangen edge cases (occlusion, bad lighting). Privacy: fallback Gaussian blur van unblurred faces. Quality control prevents garbage in training set.

**Toekomstige verbetering**: ML-based blur detection model + confidence tagging per pixel
- *Onderbouwing*: Huidge blur detection (edge variance < 1000) = heuristic, tuned op één camera. Real ML model (CNN-based Laplacian variance) = robuuster over setups. Confidence tags helpen humans prioriteren (low-conf first).

---

### 7. Standing Pose Filter

**Bedoeling**: YOLO pose detection extraheert keypoints. We checken: leg angle > 130° en body height > 45% image height. Skip zittende/buigende poses, skip kleine/verre personen.

**Waarom**: Dataset consistency. Kledingsegmentatie eenvoudiger voor upright personas (standard pose). YOLO pose = snel (<10ms). Thresholds tunable per omgeving (camera angle, lighting).

**Toekomstige verbetering**: Hand distance + face orientation + crowd detection checks
- *Onderbouwing*: Hands raised = "waving" pose, slecht voor kleding analyse. Face profile = slechte segmentation (zijkant gezicht niet in clothing labels). Multiple persons = noisy (1 person per frame). Extra checks = schoner dataset.

---

### 8. Person Tracking & Deduplication

**Bedoeling**: Stateful IoU-based tracking tussen frames. Stability counter: save persoon enkel als 8+ consecutive frames stabil. Track timeout 30s: persoon >30s weg = vergeten (later opnieuw mogelijk).

**Waarom**: Voorkomt "flicker" saves (jittery detections saved meerdere keren). Stability = scherpe, goed verlichte captures. Configurable per environment/lighting.

**Toekomstige verbetering**: Re-identification (ReID) model voor cross-session deduplication
- *Onderbouwing*: Huidge tracking reset bij persoon verdwijning. Bij lange deployments (maanden capture)? Zelfde persoon kan > 1× in finale dataset. BioCLIP/DeepSORT embeddings herkennen zelfde persoon over days. Essential voor production.

---

## Sleutel Files

| File | Doel |
|------|------|
| `main.py` | FastAPI app, lifespan context, routers inladen |
| `src/model/segmentation/predictor.py` | Model loading, inference, preprocessing |
| `src/backend/api/camera_stream.py` | Live stream endpoints, camera threading |
| `src/model/training/trainer.py` | Generic training loop, run directory management |
| `src/model/utils/person_extraction.py` | Persoon tracking, deduplication logic |

---

## Data Flow

```
1. Camera Capture
   ↓
2. YOLO Pose Detection + Standing Filter
   ↓
3. Face Blur (MediaPipe)
   ↓
4. Person Extraction & Tracking
   ↓
5. Save to dataset_creation_runs/
   ↓
6. Watch Service: Auto-run Segmentation Inference
   ↓
7. outputs/segmentation_watch/ (model output)
   ↓
8. Human Review & Correction UI
   ↓
9. human_corrections/ (Final Dataset)
```

---

## To-Do: Toekomstige Features & Advisering

Deze aanbevelingen volgen direct uit de 8 kernontwerp keuzes hierboven. Ze zijn onderbouwd en klaar voor prioritering.

**Uit Kernkeuze #1: Modular Training**
- [ ] Multi-GPU training met `torch.distributed.launch` (nodig bij 2M+ images)
- **Kies NIET voor**: Hand-tuned parameter servers of custom distributed training; `torch.distributed` is proven en maintained door PyTorch core team.

**Uit Kernkeuze #2: Config-Driven Inference**
- [ ] Environment variables override van YAML defaults (essentieel voor Docker/Kubernetes)
- **Kies NIET voor**: Hardcoded environment variables in application code; extraheer altijd naar config files.

**Uit Kernkeuze #3: Threading voor Camera**
- [ ] Migreer naar `asyncio` + thread pool (beter lifespan management, graceful shutdown)
- **Kies NIET voor**: Raw OS threads in production; `asyncio` integreert beter met FastAPI architectuur.

**Uit Kernkeuze #5: Experiment Tracking**
- [ ] MLflow of Weights & Biases integration (nodig voor 1000+ runs, team collaboration)
- **Kies NIET voor**: Handmatige experiment management via spreadsheets; W&B geeft reproduceerbare links + auto-hyperparameter suggestions.

**Uit Kernkeuze #6: DeepLabV3 Model**
- [ ] SegFormer benchmarking bij >100K images (moderne Transformer-based alternative)
- **Kies NIET voor**: U-Net voor kledingsegmentatie (te simpel, minder spatial context). Kies NIET voor Mask R-CNN (overkill: instance segmentation is onnodig voor kleding pixels).

**Uit Kernkeuze #6: Human-in-Loop Validation**
- [ ] ML-based blur detection (CNN-based Laplacian variance, robuuster dan edge heuristics)
- [ ] Confidence tagging per pixel (help humans prioriteren: low-confidence regions first)
- **Kies NIET voor**: Handmatige blur detection thresholds per camera setup; trainable model = one-size-fits-all.

**Uit Kernkeuze #7: Standing Pose Filter**
- [ ] Hand distance checks (skip waving gestures, irrelevant voor kledingsegmentatie)
- [ ] Face orientation checks (skip profile poses, slechte segmentation van gezicht)
- [ ] Crowd detection (reject frames met 2+ personen, dataset consistency)
- **Kies NIET voor**: Simpele height filtering; kinematische checks (leg angle, body aspect) = veel beter.

**Uit Kernkeuze #8: Person Tracking**
- [ ] Re-identification (ReID) model voor cross-session deduplication (BioCLIP/DeepSORT embedding)
- **Kies NIET voor**: Hardcoded appearance thresholds (kleding verandert, lichaamsvorm varieert); ReID model = robust over weken/maanden.

---

## Model Selectie: DeepLabV3 Uitgebreide Analyse

Dit project koos voor **DeepLabV3 met ResNet50 backbone, trained from scratch**. Hier de volledige reasoning:

### Waarom Semantic Segmentation (niet Instance)?
Kleding is **per-pixel labeling**: we willen weten welke pixel = shirt, welke = jeans, welke = shoes. Instance segmentation (Mask R-CNN) is overkill: het scheidt *individu A's broek* van *individu B's broek*, wat niet relevant is voor kledingsegmentatie. Semantic segmentation = gewoon "alle broeken dezelfde klasse".

### Waarom DeepLabV3 (niet U-Net)?
- **DeepLabV3**: Atrous (dilated) convolutions → grotere receptive field zonder pooling loss. Perfecte combination van accuracy + speed.
- **U-Net**: 2015-era architecture. Werkt goed voor medical imaging (<512x512), maar minder spatial context voor full-body clothing.
- **SegFormer**: Modernere (2021) Transformer-based alternative. **Onderuit voor nu**: dataset is ~50K images. Transformers need >100K voor optimale performance. Bij 1M images: definitely proberen.

### Waarom ResNet50 backbone (niet ResNet101/EfficientNet)?
- **ResNet50**: 50M parameters, ~0.15-0.2s per 512x512 image op CPU. Trade-off tussen accuracy en speed.
- **ResNet101**: 44M parameters, ~30% slower, marginaal beter accuracy. Niet waard voor dit use case.
- **EfficientNet**: Sneller dan ResNet50, maar minder community support in segmentation codebases.

### Waarom from-scratch (geen ImageNet pretrain)?
ImageNet features = natuurlijke objecten (dieren, voertuigen, planten). Kleding pixels zijn **veel anders**: geen duidelijke edges, veel texture overlap. Studies tonen aan: dari scratch training voor kleding geeft **beter local features** dan ImageNet pretrain. Plus: meer controle over architecture (geen hidden assumptions van ImageNet).

### Wanneer Evalueren we Alternatieven?
- **SegFormer**: Evalueren als dataset > 100K images en inference latency < 50ms nodig is
- **Mask R-CNN**: Nooit nodig tenzij we *per-persoon* kleding items willen tracken over video frames
- **FCN** (fully convolutional): Ouder, minder accurate; skip.

---

**Doc Generated**: 2026-05-27  
**Format**: 8 Kernkeuzes + Toekomstige Features (extracted from design decisions) + Model Analyse  
**Klaar voor**: Advisering aan stakeholders
