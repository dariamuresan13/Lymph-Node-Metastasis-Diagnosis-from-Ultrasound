# Lymph Node Metastasis Diagnosis from Ultrasound Images

Medical image analysis pipeline for lymph node assessment using multimodal ultrasound data.  
The system combines deep learning segmentation with modality-specific feature extraction to support malignancy assessment.

---

## Purpose

This project builds an end-to-end, interpretable pipeline for lymph node assessment from multimodal ultrasound images.  
A U-Net model is trained on expert-annotated standard ultrasound images to segment the lymph node, and the resulting mask is reused to extract modality-specific indicators from Doppler (vascularity) and elastography (stiffness). The pipeline produces image-level suspicion outputs and aggregates results at patient level, exporting structured CSV reports for follow-up analysis.

---

## Pipeline Overview

1. **Lymph node segmentation**
   - U-Net model trained on expert-annotated standard ultrasound images

2. **Morphological feature extraction**
   - short axis
   - long axis
   - shape ratio
   - contour definition
   - shape irregularity
   - hilum detection

3. **Multimodal ultrasound analysis**
   - Doppler vascularity analysis
   - Elastography stiffness estimation

4. **Decision support**
   - interpretable malignancy indicators
   - image-level suspicion classification
   - patient-level aggregation

---

## Technologies

- Python
- PyTorch
- U-Net segmentation
- OpenCV
- NumPy / Pandas
- Medical image preprocessing
- HSV color analysis

---

## Output

- Image-level analysis results
- Patient-level diagnosis summary
- CSV reports for further evaluation

---

## Project Structure

- `code/` – notebooks for training and experiments
  - `unet.ipynb` – U-Net training on standard ultrasound + segmentation evaluation
  - `unet_doppler.ipynb` – Doppler pipeline run (segmentation reuse + vascularity analysis)
  - `unet_elasto.ipynb` – Elastography pipeline run (segmentation reuse + stiffness analysis)

- `core/` – reusable pipeline modules
  - `common_core.py` – shared utilities (preprocessing, post-processing, contour extraction)
  - `standard_core.py` – standard ultrasound feature extraction (morphology + indicators)
  - `doppler_core.py` – Doppler feature extraction (flow detection + distribution)
  - `elasto_core.py` – elastography feature extraction (ROI mapping + stiffness estimation)
  - `runner.ipynb` – end-to-end runner for 2022/2023 datasets + CSV export
  - `results_all_images.csv` – image-level outputs
  - `results_per_patient.csv` – patient-level aggregation
