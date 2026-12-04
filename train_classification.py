"""Train Custom CNN and EfficientNetB0 transfer-learning classifiers."""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from src.models import build_custom_cnn, build_efficientnet, IMG_SIZE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "classification"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CLASSES = ["bird", "drone"]

def datasets(batch):
    train = tf.keras.utils.image_dataset_from_directory(
        DATA/"train", image_size=IMG_SIZE, batch_size=batch,
        label_mode="binary", class_names=CLASSES, shuffle=True, seed=42)
    valid = tf.keras.utils.image_dataset_from_directory(
        DATA/"valid", image_size=IMG_SIZE, batch_size=batch,
        label_mode="binary", class_names=CLASSES, shuffle=False)
    test = tf.keras.utils.image_dataset_from_directory(
        DATA/"test", image_size=IMG_SIZE, batch_size=batch,
        label_mode="binary", class_names=CLASSES, shuffle=False)
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomContrast(0.15),
    ])
    train = train.map(lambda x,y:(aug(x,training=True),y), num_parallel_calls=tf.data.AUTOTUNE)
    return (train.prefetch(tf.data.AUTOTUNE),
            valid.prefetch(tf.data.AUTOTUNE), test.prefetch(tf.data.AUTOTUNE))

def evaluate(model, test, name):
    y_true=np.concatenate([y.numpy().ravel() for _,y in test]).astype(int)
    probs=model.predict(test, verbose=0).ravel()
    y_pred=(probs>=0.5).astype(int)
    report=classification_report(y_true,y_pred,target_names=CLASSES,output_dict=True,zero_division=0)
    (REPORTS/f"{name}_classification_report.json").write_text(json.dumps(report,indent=2))
    disp=ConfusionMatrixDisplay(confusion_matrix(y_true,y_pred),display_labels=CLASSES)
    disp.plot(cmap="Blues",values_format="d")
    plt.title(f"{name} - Test Confusion Matrix")
    plt.tight_layout(); plt.savefig(REPORTS/f"{name}_confusion_matrix.png",dpi=160); plt.close()
    return {"model":name,"test_accuracy":report["accuracy"],
            "bird_precision":report["bird"]["precision"],"bird_recall":report["bird"]["recall"],
            "drone_precision":report["drone"]["precision"],"drone_recall":report["drone"]["recall"],
            "macro_f1":report["macro avg"]["f1-score"]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=["both","cnn","efficientnet"],default="both")
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch-size",type=int,default=32)
    args=parser.parse_args()
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    train,valid,test=datasets(args.batch_size)
    builders={"cnn":build_custom_cnn,"efficientnet":build_efficientnet}
    selected=list(builders) if args.model=="both" else [args.model]
    rows=[]
    for name in selected:
        model=builders[name]()
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(MODELS/f"{name}.keras",monitor="val_loss",save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.3,patience=2,min_lr=1e-6),
        ]
        start=time.time()
        history=model.fit(train,validation_data=valid,epochs=args.epochs,callbacks=callbacks)
        elapsed=time.time()-start
        model=tf.keras.models.load_model(MODELS/f"{name}.keras")
        result=evaluate(model,test,name); result["training_seconds"]=round(elapsed,1); rows.append(result)
        pd.DataFrame(history.history).to_csv(REPORTS/f"{name}_training_history.csv",index=False)
        # Save learning curves
        hist=pd.DataFrame(history.history)
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        hist[["accuracy","val_accuracy"]].plot(ax=ax[0],title="Accuracy")
        hist[["loss","val_loss"]].plot(ax=ax[1],title="Loss")
        fig.tight_layout(); fig.savefig(REPORTS/f"{name}_learning_curves.png",dpi=160); plt.close(fig)
        print(f"{name} test accuracy: {result['test_accuracy']:.4f}")
    comparison=pd.DataFrame(rows).sort_values("macro_f1",ascending=False)
    comparison.to_csv(REPORTS/"model_comparison.csv",index=False)
    winner=comparison.iloc[0]["model"]
    (MODELS/"best_classifier.txt").write_text(winner)
    print("\nModel comparison:\n",comparison.to_string(index=False))
    print(f"Best classifier by macro-F1: {winner}")
if __name__=="__main__": main()
