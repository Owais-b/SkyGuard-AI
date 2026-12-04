# Requirements extracted from the internship brief

**Problem:** Classify aerial images into Bird or Drone and optionally detect/localize objects in scenes. Use cases listed: wildlife protection, security/defense surveillance, airport bird-strike prevention, and environmental research.

**Required classification workflow:** inspect dataset and class balance; normalize pixels to [0,1]; resize to 224×224; augment with rotation/flipping/zoom/brightness/cropping; build a custom CNN and transfer-learning model; train with EarlyStopping and ModelCheckpoint; report accuracy, precision, recall, F1; evaluate with confusion matrix/classification report and learning curves; compare models and save the best for deployment.

**Optional detection:** YOLOv8 using provided YOLO-format `.txt` labels and `data.yaml`; train, validate and run inference.

**Deployment:** Streamlit upload UI showing Bird/Drone prediction and confidence; optional bounding-box detection.

**Deliverables:** trained models, Streamlit app, scripts/notebooks for preprocessing/training/evaluation, model comparison report, GitHub documentation, commented code and a demo video.

**Timeline in brief:** 14 days from assignment.

**Dataset count note:** the brief's stated detection split counts do not match the files counted in the supplied archive. See README for both sets of counts.