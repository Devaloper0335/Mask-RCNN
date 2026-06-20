"""
Mask R-CNN: Instance Segmentation
Paper: He et al. (2017) "Mask R-CNN"
Tasks: Object Detection + Instance Segmentation
Backbone: ResNet-101 + FPN
"""
import numpy as np
import json

COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic_light', 'fire_hydrant',
    'stop_sign', 'parking_meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports_ball', 'kite', 'baseball_bat', 'baseball_glove', 'skateboard',
    'surfboard', 'tennis_racket', 'bottle', 'wine_glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot_dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted_plant', 'bed', 'dining_table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell_phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy_bear', 'hair_drier', 'toothbrush'
]

COLORS = [
    '#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7','#DDA0DD','#98D8C8',
    '#F7DC6F','#BB8FCE','#82E0AA','#F1948A','#85C1E9','#F0B27A','#76D7C4',
    '#C39BD3','#FAD7A0','#A9CCE3','#A8D5A2','#F9E79F','#D2B4DE'
]

ARCHITECTURE = {
    "name": "Mask R-CNN",
    "backbone": "ResNet-101 + FPN (Feature Pyramid Network)",
    "total_params": 60_000_000,
    "tasks": ["Object Detection", "Instance Segmentation"],
    "input_size": "Any (stride 32)",
    "num_classes": 81,
    "roi_align": True,
    "mask_branch": "FCN (28×28 mask per instance)"
}

def mock_detect(image_h=480, image_w=640, num_objects=None):
    """Mock detection with bounding boxes and masks."""
    if num_objects is None:
        num_objects = np.random.randint(1, 8)
    
    detections = []
    used_classes = set()
    
    for i in range(num_objects):
        # Random class (avoid background)
        cls_id = np.random.randint(1, min(len(COCO_CLASSES), 20))
        cls_name = COCO_CLASSES[cls_id]
        
        # Random bounding box
        x1 = int(np.random.uniform(0.05, 0.7) * image_w)
        y1 = int(np.random.uniform(0.05, 0.6) * image_h)
        x2 = int(x1 + np.random.uniform(0.1, 0.5) * image_w)
        y2 = int(y1 + np.random.uniform(0.1, 0.5) * image_h)
        x2, y2 = min(x2, image_w-1), min(y2, image_h-1)
        
        # Random mask (simplified as polygon points)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        w, h = (x2-x1), (y2-y1)
        mask_points = [
            [cx - w*0.4, cy - h*0.3],
            [cx + w*0.35, cy - h*0.4],
            [cx + w*0.45, cy + h*0.2],
            [cx + w*0.1, cy + h*0.45],
            [cx - w*0.35, cy + h*0.3],
        ]
        
        detections.append({
            "id": i+1,
            "class_id": int(cls_id),
            "class_name": cls_name,
            "confidence": float(round(np.random.uniform(0.65, 0.99), 3)),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "width": x2-x1, "height": y2-y1},
            "mask_polygon": [[int(p[0]), int(p[1])] for p in mask_points],
            "area": (x2-x1)*(y2-y1),
            "color": COLORS[i % len(COLORS)]
        })
    
    # Sort by confidence
    detections.sort(key=lambda x: x['confidence'], reverse=True)
    
    return {
        "num_detections": len(detections),
        "detections": detections,
        "image_size": {"height": image_h, "width": image_w},
        "model": "Mask R-CNN"
    }

if __name__ == "__main__":
    print("Mask R-CNN Demo:")
    result = mock_detect()
    print(f"Detected {result['num_detections']} objects:")
    for d in result['detections']:
        print(f"  [{d['id']}] {d['class_name']:20s} conf={d['confidence']:.2f} bbox={d['bbox']}")
