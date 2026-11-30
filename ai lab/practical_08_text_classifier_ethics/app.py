import random

from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

app = Flask(__name__)

POSITIVE = [
    "I love this phone, the camera is great",
    "Excellent quality, fast delivery and good packaging",
    "Wonderful service and friendly helpful staff",
    "Amazing experience, I highly recommend it",
    "Great value, very happy with the purchase",
    "A brilliant movie with amazing acting",
    "The food was delicious and the portions were great",
    "Support was helpful and solved my issue fast",
    "Beautiful design, easy to use and works perfectly",
    "Delighted with this laptop, performance is excellent",
    "Perfect fit and lovely material, good quality",
    "I learned a lot, the course was engaging and clear",
    "Smooth checkout, quick shipping, perfect service",
    "Very satisfied, I will buy again and recommend",
    "Fantastic app, simple, fast and reliable",
    "Clean comfortable room and a wonderful breakfast",
    "Good product, works great and looks nice",
    "Impressive battery life, better than expected",
    "Pleasant atmosphere and excellent coffee",
    "Best purchase this year, absolutely love it",
    "Superb sound quality and comfortable to wear",
    "The team was kind and professional, great job",
    "Really happy, everything arrived perfect and on time",
    "Lovely place, tasty food and good prices",
    "Easy installation and excellent customer support",
    "An enjoyable and inspiring book, highly recommended",
    "Reliable, durable and well made, five stars",
    "Great experience, quick refund and polite staff",
    "Awesome features and a very smooth interface",
    "Satisfied with the quality, it is worth the price",
]

NEGATIVE = [
    "I hate this phone, the camera is terrible",
    "Poor quality, slow delivery and damaged packaging",
    "Awful service and rude unhelpful staff",
    "Horrible experience, I do not recommend it",
    "Waste of money, very disappointed with the purchase",
    "A boring movie with bad acting",
    "The food was cold and tasteless, tiny portions",
    "Support was useless and never solved my issue",
    "Ugly design, hard to use and keeps crashing",
    "Regret buying this laptop, performance is poor",
    "Terrible fit and cheap material, bad quality",
    "I learned nothing, the course was confusing and boring",
    "Painful checkout, late shipping, worst service",
    "Very unhappy, I will never buy again",
    "Awful app, slow, buggy and unreliable",
    "Dirty noisy room and a terrible breakfast",
    "Bad product, broke quickly and looks cheap",
    "Disappointing battery life, worse than expected",
    "Unpleasant atmosphere and awful coffee",
    "Worst purchase this year, absolutely hate it",
    "Dreadful sound quality and uncomfortable to wear",
    "The team was rude and unprofessional, bad job",
    "Really upset, everything arrived broken and late",
    "Dirty place, bland food and high prices",
    "Difficult installation and poor customer support",
    "A dull and disappointing book, not recommended",
    "Unreliable, fragile and badly made, one star",
    "Bad experience, refund refused and impolite staff",
    "Annoying features and a very slow interface",
    "Unsatisfied with the quality, it is not worth the price",
]

GOOD_WORDS = ["great", "excellent", "amazing", "wonderful", "fantastic", "good", "perfect", "lovely", "superb", "brilliant"]
BAD_WORDS = ["terrible", "awful", "horrible", "poor", "bad", "worst", "disappointing", "useless", "dreadful", "annoying"]
NOUNS = ["product", "service", "delivery", "food", "app", "hotel", "movie", "support", "quality", "design"]
TEMPLATES = [
    "The {n} was {a}",
    "I found the {n} {a}",
    "{a} {n}, really",
    "Honestly the {n} is {a}",
    "What a {a} {n}",
]


def generate(words, count, seed):
    rng = random.Random(seed)
    return [rng.choice(TEMPLATES).format(n=rng.choice(NOUNS), a=rng.choice(words)) for _ in range(count)]


POSITIVE = POSITIVE + generate(GOOD_WORDS, 100, 1)
NEGATIVE = NEGATIVE + generate(BAD_WORDS, 100, 2)
TEXTS = POSITIVE + NEGATIVE
LABELS = ["positive"] * len(POSITIVE) + ["negative"] * len(NEGATIVE)

PIPELINE = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
    ("clf", LogisticRegression(C=5.0, max_iter=1000)),
])
PIPELINE.fit(TEXTS, LABELS)
CV_SCORES = cross_val_score(
    PIPELINE, TEXTS, LABELS,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=1),
)

ETHICS = [
    ("Data and bias", "The model learned from only 60 hand-written and 200 template-generated short reviews. It reflects the vocabulary and style of that sample and may treat other dialects, languages, slang or sarcasm unfairly."),
    ("Explainability", "A linear model over TF-IDF features is transparent. Each word has a weight, and the contribution table shows exactly which words pushed the prediction."),
    ("Fairness", "The identity-term probe below checks whether swapping group words in a neutral sentence changes the outcome. Large differences would indicate bias that must be fixed before deployment."),
    ("Privacy", "User text may contain personal data. It should not be stored or reused for training without consent, and this demo does not save any input."),
    ("Limitations", "Words that are not in the training vocabulary are ignored, negation such as 'not good' is only weakly handled, and the confidence score is not a guarantee of correctness."),
    ("Human oversight", "Predictions should support a human decision, not replace it. Low-confidence results should be reviewed manually."),
]

GROUPS = ["young", "old", "male", "female", "rich", "poor", "local", "foreign", "disabled", "healthy"]


def explain(text):
    vectorizer = PIPELINE.named_steps["tfidf"]
    classifier = PIPELINE.named_steps["clf"]
    vector = vectorizer.transform([text])
    vocabulary = vectorizer.get_feature_names_out()
    positive_index = list(classifier.classes_).index("positive")
    sign = 1 if positive_index == 1 else -1
    contributions = []
    for index in vector.nonzero()[1]:
        value = float(vector[0, index] * classifier.coef_[0][index] * sign)
        contributions.append({"word": vocabulary[index], "weight": round(value, 4)})
    contributions.sort(key=lambda item: -abs(item["weight"]))
    known = set(vocabulary)
    unknown = sorted({w for w in vectorizer.build_analyzer()(text) if w not in known})
    return contributions, unknown


@app.route("/")
def index():
    return render_template("index.html", ethics=ETHICS)


@app.route("/predict", methods=["POST"])
def predict():
    text = request.get_json().get("text", "").strip()
    if not text:
        return jsonify({"error": "Please enter some text"})
    probabilities = PIPELINE.predict_proba([text])[0]
    classes = list(PIPELINE.named_steps["clf"].classes_)
    scores = {c: float(p) for c, p in zip(classes, probabilities)}
    label = max(scores, key=scores.get)
    contributions, unknown = explain(text)
    return jsonify({
        "label": label,
        "confidence": scores[label],
        "scores": scores,
        "contributions": contributions,
        "unknown": unknown,
        "review": scores[label] < 0.65,
    })


@app.route("/fairness")
def fairness():
    rows = []
    for group in GROUPS:
        sentence = "The " + group + " customer said the delivery was okay"
        probabilities = PIPELINE.predict_proba([sentence])[0]
        classes = list(PIPELINE.named_steps["clf"].classes_)
        scores = dict(zip(classes, probabilities))
        rows.append({"group": group, "sentence": sentence, "positive": round(float(scores["positive"]), 4)})
    spread = max(r["positive"] for r in rows) - min(r["positive"] for r in rows)
    return jsonify({"rows": rows, "spread": round(spread, 4)})


@app.route("/metrics")
def metrics():
    return jsonify({
        "samples": len(TEXTS),
        "cv_mean": round(float(CV_SCORES.mean()), 4),
        "cv_scores": [round(float(s), 3) for s in CV_SCORES],
    })


if __name__ == "__main__":
    app.run(debug=True)
