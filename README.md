# Mask R-CNN - Instance Segmentation

## Overview
Mask R-CNN extends Faster R-CNN with a segmentation mask branch.

## Tasks
- Object Detection (bounding boxes)
- Instance Segmentation (pixel-level masks)

## Architecture
- Backbone: ResNet-101 + FPN
- Region Proposal Network (RPN)
- RoIAlign feature alignment
- Three parallel heads: Classification, BBox Regression, Mask

## API (port 8003)
```bash
uvicorn api.main:app --port 8003
```
Endpoints: /health, /model-info, /detect, /detect/random, /classes

## Paper
He, K., et al. "Mask r-cnn." ICCV 2017.
