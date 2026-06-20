"""Mask R-CNN FastAPI Backend"""
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
import numpy as np, sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from mask_rcnn_model import mock_detect, ARCHITECTURE, COCO_CLASSES, COLORS

app = FastAPI(title="Mask R-CNN API", description="Instance Segmentation with Mask R-CNN", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root(): return {"message": "Mask R-CNN Instance Segmentation API", "docs": "/docs"}

@app.get("/health")
def health(): return {"status": "healthy", "model": "Mask R-CNN", "tasks": ["detection", "segmentation"]}

@app.get("/model-info")
def model_info():
    return {**ARCHITECTURE, "paper": "He et al. (2017) - ICCV Best Paper",
            "key_innovations": ["RoIAlign (vs RoIPool)", "Parallel mask branch", "Decoupled classification and segmentation"],
            "applications": ["Medical imaging", "Autonomous driving", "Video segmentation"]}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    return {"success": True, "filename": file.filename, **mock_detect()}

@app.post("/detect/random")
def detect_random(num_objects: int = Query(default=None, ge=1, le=10)):
    return {"success": True, **mock_detect(num_objects=num_objects)}

@app.get("/classes")
def classes(): return {"classes": COCO_CLASSES, "num_classes": len(COCO_CLASSES)}

if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8003)
