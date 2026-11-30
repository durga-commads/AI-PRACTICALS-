import time

from flask import Flask, jsonify, render_template, request
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

DATASETS = {
    "iris": ("Iris flowers", load_iris),
    "wine": ("Wine cultivars", load_wine),
    "cancer": ("Breast cancer", load_breast_cancer),
}


def build_models(k, depth, seed):
    return [
        ("k-Nearest Neighbours", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))),
        ("Decision Tree", DecisionTreeClassifier(max_depth=depth, random_state=seed)),
        ("Naive Bayes", GaussianNB()),
        ("Perceptron", make_pipeline(StandardScaler(), Perceptron(max_iter=1000, random_state=seed))),
    ]


@app.route("/")
def index():
    return render_template("index.html", datasets=[(k, v[0]) for k, v in DATASETS.items()])


@app.route("/compare", methods=["POST"])
def compare():
    data = request.get_json()
    try:
        key = data.get("dataset", "iris")
        test_size = float(data.get("test_size", 0.3))
        k = int(data.get("k", 5))
        depth_raw = str(data.get("depth", "")).strip()
        depth = int(depth_raw) if depth_raw else None
        seed = int(data.get("seed", 42))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid parameter values"})
    if key not in DATASETS or not 0.1 <= test_size <= 0.5 or k < 1 or (depth is not None and depth < 1):
        return jsonify({"error": "Use test size 0.1 to 0.5, k >= 1 and depth >= 1"})
    dataset = DATASETS[key][1]()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=test_size, random_state=seed, stratify=dataset.target
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = []
    for name, model in build_models(k, depth, seed):
        began = time.perf_counter()
        model.fit(x_train, y_train)
        train_ms = (time.perf_counter() - began) * 1000
        predicted = model.predict(x_test)
        results.append({
            "name": name,
            "accuracy": round(accuracy_score(y_test, predicted), 4),
            "precision": round(precision_score(y_test, predicted, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_test, predicted, average="weighted", zero_division=0), 4),
            "f1": round(f1_score(y_test, predicted, average="weighted", zero_division=0), 4),
            "cv": round(float(cross_val_score(model, dataset.data, dataset.target, cv=folds).mean()), 4),
            "train_ms": round(train_ms, 2),
            "matrix": confusion_matrix(y_test, predicted).tolist(),
        })
    return jsonify({
        "results": results,
        "classes": [str(c) for c in dataset.target_names],
        "train_size": len(y_train),
        "test_size": len(y_test),
        "features": int(dataset.data.shape[1]),
    })


if __name__ == "__main__":
    app.run(debug=True)
