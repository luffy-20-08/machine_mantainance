import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import wandb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

wandb.login(key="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")
wandb.init(project="actuator-predictive-maintenance", name="ensemble-run-1")

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
df = pd.read_csv(url)

print("Dataset shape:", df.shape)
print(df.head())

df = df.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"])

le = LabelEncoder()
df["Type"] = le.fit_transform(df["Type"])

X=df.drop(columns=["Machine failure"])
y=df["Machine failure"]

X_train,X_test,y_train,y_test = train_test_split(
    X, y, test_size=0.2,random_state=42,stratify=y
)

print("\nRunning tree-count sweep to plot accuracy vs number of trees...")
tree_counts =[10,25,50,75,100,150,200,250,300]

for n in tree_counts:
    temp_rf=RandomForestClassifier(
        n_estimators=n,
        max_depth=None,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    temp_rf.fit(X_train,y_train)
    temp_pred=temp_rf.predict(X_test)
    temp_acc=accuracy_score(y_test, temp_pred)
    print(f"Trees:{n}->Accuracy: {temp_acc:.4f}")
    wandb.log({"n_trees":n,"accuracy_vs_trees": temp_acc})

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train,y_train)
y_pred=rf.predict(X_test)

acc=accuracy_score(y_test, y_pred)
report=classification_report(y_test,y_pred,output_dict=True)
cm=confusion_matrix(y_test,y_pred)

print(f"\nEnsemble Accuracy:{acc:.4f}")
print("\nClassification Report:\n",classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n",cm)

wandb.log({
    "accuracy":acc,
    "precision_failure":report["1"]["precision"],
    "recall_failure":report["1"]["recall"],
    "f1_failure":report["1"]["f1-score"],
})

importances=rf.feature_importances_
feature_names=X.columns

plt.figure(figsize=(8, 5))
plt.barh(feature_names,importances)
plt.xlabel("Importance")
plt.title("Feature Importance(Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
wandb.log({"feature_importance":wandb.Image("feature_importance.png")})
plt.show()

plt.figure(figsize=(5, 4))
plt.imshow(cm,cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0,1],["No Failure","Failure"])
plt.yticks([0,1],["No Failure","Failure"])
for i in range(2):
    for j in range(2):
        plt.text(j,i,str(cm[i,j]),ha="center",va="center",color="black")
plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png")
wandb.log({"confusion_matrix":wandb.Image("confusion_matrix.png")})
plt.show()

wandb.finish()

print("\nDone.Charts saved:feature_importance.png,confusion_matrix.png")