<div align="center">

# Scene Recognition and Automatic Labeling

<p><em>A modular multimodal vision pipeline combining object detection, optical flow, action inference, and language-grounded captioning</em></p>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

</div>

---

![Annotated scene output](https://github.com/user-attachments/assets/64337aaf-dff5-42d8-af89-25ea80249fdf)

*Every detected object is enclosed by a color-coded bounding box and labeled with a BLIP-generated caption. A global scene description is placed at the bottom.*

---

## Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Module Reference](#module-reference)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Overview

This project implements a **hybrid classical + deep learning** framework for scene recognition and automatic labeling. Given an image or a video frame pair, the system:

- Detects and segments every object using **Mask R-CNN** (COCO pretrained, 80 classes)
- Extracts salient visual features with classical **SIFT / ORB** keypoints
- Estimates per-pixel motion between video frames via **Farneback dense optical flow**
- Infers semantic actions per object using **IoU overlap and motion magnitude rules**
- Generates natural-language descriptions at both the global and per-object level using **BLIP**
- Produces richly annotated output images and video frames

The system is intentionally modular — each stage lives in its own `src/` file and can be swapped independently, making it straightforward to upgrade individual components without touching the rest of the pipeline.

> For full methodology, ablation experiments, and analysis see [`WRITE-UP.pdf`](WRITE-UP.pdf).

---

## Pipeline

```
Input image / video frames
         │
         ▼
Object Detection          ←  Mask R-CNN  |  boxes, masks, class labels
         │
         ▼
Keypoint Extraction       ←  SIFT / ORB  |  up to 300 keypoints per image
         │
         ▼
Optical Flow (optional)   ←  Farneback   |  dense motion vectors on frame pairs
         │
         ▼
Action Inference          ←  IoU + flow  |  "riding bicycle", "moving", …
         │
         ▼
Caption Generation        ←  BLIP        |  global scene + per-object crop captions
         │
         ▼
Annotated Output          ←  PIL         |  composited boxes, masks, keypoints, captions
```

---

## Results

Measured on 3 lecture-hall test images using CPU inference:

| Metric | Value | Notes |
|---|---|---|
| Detection AP (Mask R-CNN) | 0.82 | COCO pretrained baseline |
| Global caption CLIP score | 0.30 | Average over test set |
| Per-object caption CLIP score | 0.24 | Mean per-object relevance |
| Avg. objects detected per image | 28 | |
| Avg. inference time | 36 s / image | CPU, BLIP-dominated |

**Ablation findings:** removing the optical flow stage reduces action detection precision by ~20%; removing per-object captioning measurably reduces human-rated relevance scores.

### Video output samples

<img width="1920" alt="Annotated video frame 1" src="https://github.com/user-attachments/assets/7834bc58-3dd9-4f54-852f-e3e31906600d" />

<img width="1920" alt="Annotated video frame 2" src="https://github.com/user-attachments/assets/ab29864e-ab22-4857-b2fd-56aea539efa7" />

---

## Getting Started

### Prerequisites

- Python 3.9 or later
- pip

> A GPU is recommended for faster inference but the full pipeline runs on CPU.

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/Scene-Recognition-And-Automatic-Labeling.git
cd Scene-Recognition-And-Automatic-Labeling
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

Model weights for Mask R-CNN and BLIP are downloaded automatically from PyTorch Hub and Hugging Face on first run — no manual download needed.

### Running the pipeline

**Single image**

Place your input at `data/input.jpg` and run:

```bash
python run_test.py
```

The annotated result is saved to `output/annotated.jpg` and shown inline.

**Video frame pair**

Place two consecutive frames at `data/frame_000.jpg` and `data/frame_001.jpg`. The pipeline detects the pair automatically and adds optical flow computation.

**Jupyter / VS Code**

```bash
pip install ipykernel
python -m ipykernel install --user --name scene-vision-venv --display-name "SceneVision (venv)"
```

Open any `.ipynb` file in VS Code and select **SceneVision (venv)** as the kernel.

---

## Project Structure

```
Scene-Recognition-And-Automatic-Labeling/
│
├── data/                     # Input images and video frames
│   ├── input.jpg
│   ├── frame_000.jpg
│   └── frame_001.jpg
│
├── output/                   # Generated annotated outputs
│   └── annotated.jpg
│
├── src/                      # Core vision modules
│   ├── detect.py             # Mask R-CNN object detection wrapper
│   ├── features.py           # SIFT / ORB keypoint extraction
│   ├── flow.py               # Farneback dense optical flow
│   ├── actions.py            # IoU + motion heuristic action inference
│   ├── caption.py            # BLIP global and per-object captioning
│   ├── viz.py                # PIL annotation and visualization utilities
│   └── __init__.py
│
├── run_test.py               # Main driver — runs the full pipeline
├── requirements.txt
├── WRITE-UP.pdf              # Full project report and methodology
└── README.md
```

---

## Module Reference

| Module | Purpose |
|---|---|
| `detect.py` | Wraps pretrained Mask R-CNN; returns boxes, class labels, confidence scores, and instance segmentation masks |
| `features.py` | Computes SIFT or ORB keypoints on a grayscale image and draws them as an RGBA overlay |
| `flow.py` | Runs Farneback optical flow on a frame pair; returns the raw `(H, W, 2)` flow array and an HSV visualization |
| `actions.py` | Applies IoU thresholds and motion magnitude to assign an action string per detection (e.g. `"riding bicycle"`, `"moving"`, `"present"`) |
| `caption.py` | Loads BLIP lazily on first call; generates one global caption for the full image and one short caption per object crop |
| `viz.py` | Alpha-composites bounding boxes, masks, keypoint overlays, per-object captions, flow insets, and a global caption strip onto the final image |

---

## Known Limitations

- Objects below the detection threshold (`score_thresh=0.6`) are missed; lowering it increases false positives
- Action inference is rule-based and degrades in dense or occluded scenes
- Farneback optical flow is unstable in low-texture or motion-blurred regions
- BLIP captions for very small crops tend to be generic
- CPU inference is slow (~36 s / image), dominated by BLIP

---

## Roadmap

Planned upgrades to evolve this into a production-grade pipeline:

**Near-term**
- [ ] Deploy a live demo to [HuggingFace Spaces](https://huggingface.co/spaces) using [Gradio](https://gradio.app)
- [ ] Upgrade BLIP → [InstructBLIP](https://huggingface.co/Salesforce/instructblip-vicuna-7b) or [LLaVA-1.5](https://llava-vl.github.io/) for richer, instruction-following captions
- [ ] Add a visual question answering interface ("What is the person in red doing?")

**Model upgrades**
- [ ] Replace Mask R-CNN → [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) + [SAM2](https://github.com/facebookresearch/sam2) for open-vocabulary, text-prompted detection
- [ ] Replace IoU action heuristics → VLM-based reasoning per detection crop
- [ ] Output structured scene graphs (JSON) instead of flat caption strings

**Video**
- [ ] Add [ByteTrack](https://github.com/ifzhang/ByteTrack) for consistent object IDs across frames
- [ ] Temporal captioning with [Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA)

**Evaluation**
- [ ] Fine-tune detection or captioning head on a domain-specific dataset
- [ ] Systematic benchmark dashboard (COCO mAP, CLIPScore, CIDEr) across model variants

---

## References

1. He et al. — [Mask R-CNN](https://arxiv.org/abs/1703.06870), CVPR 2017
2. Carion et al. — [DETR: End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872), ECCV 2020
3. Radford et al. — [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), 2021
4. Li et al. — [BLIP: Bootstrapped Language-Image Pretraining](https://arxiv.org/abs/2201.12086), ICML 2022
5. Farneback — [Two-Frame Motion Estimation Based on Polynomial Expansion](https://link.springer.com/chapter/10.1007/3-540-45103-X_50), SCIA 2003
6. Teed & Deng — [RAFT: Recurrent All-Pairs Field Transforms for Optical Flow](https://arxiv.org/abs/2003.12039), ECCV 2020

**Datasets and models:** [COCO Dataset](https://cocodataset.org) · [BLIP on Hugging Face](https://huggingface.co/Salesforce/blip-image-captioning-base)

---

## Authors

**Course Project — Image Processing (EE-604)** **Professor:** Koteswar Rao Jerripothula  
**Group ID:** 4  

1. Md Tahseen Aslam (251010069)
2. Bhaskar Rajaura 
3. Kumar Harshit 
4. Swagat Kumar Jena 

---

<div align="center"><sub>For full methodology and experiments, see <a href="WRITE-UP.pdf">WRITE-UP.pdf</a></sub></div>
