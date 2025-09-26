import argparse
from ultralytics import YOLO

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset yaml (paths + names)")
    ap.add_argument("--model", default="yolov8n.pt", help="base model")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="cuda:0 or cpu")
    return ap.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device)
    # Evaluate on val to track metrics
    metrics = model.val()
    print(metrics)

if __name__ == "__main__":
    main()
