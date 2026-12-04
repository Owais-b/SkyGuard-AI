"""Train YOLOv8 object detector using the supplied YOLO-format dataset."""
from pathlib import Path
import argparse, yaml
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"detection"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="yolov8n.pt",help="e.g. yolov8n.pt or yolov8s.pt")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int,default=16)
    args=p.parse_args()
    config={"path":str(DATA.resolve()),"train":"train/images","val":"valid/images",
            "test":"test/images","nc":2,"names":["Bird","Drone"]}
    yaml_path=DATA/"data.yaml"
    yaml_path.write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    model=YOLO(args.model)
    results=model.train(data=str(yaml_path),epochs=args.epochs,imgsz=args.imgsz,
                        batch=args.batch,project=str(ROOT/"runs"/"detect"),
                        name="bird_drone_yolov8",patience=10,plots=True,
                        workers=4,exist_ok=True)
    best=Path(results.save_dir)/"weights"/"best.pt"
    (ROOT/"models").mkdir(exist_ok=True)
    import shutil
    shutil.copy2(best,ROOT/"models"/"best_yolo.pt")
    metrics=model.val(data=str(yaml_path),split="test",imgsz=args.imgsz)
    print("Best weights saved to models/best_yolo.pt")
    print(metrics)
if __name__=="__main__": main()
