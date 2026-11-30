from flask import Flask, jsonify, render_template, request
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

try:
    from pgmpy.models import DiscreteBayesianNetwork as BayesNet
except ImportError:
    from pgmpy.models import BayesianNetwork as BayesNet

app = Flask(__name__)

STATES = ["no", "yes"]

LABELS = {
    "Flu": "Flu",
    "Allergy": "Allergy",
    "Fever": "Fever",
    "Cough": "Cough",
    "Sneezing": "Sneezing",
}

EDGES = [
    ("Flu", "Fever"),
    ("Flu", "Cough"),
    ("Allergy", "Cough"),
    ("Allergy", "Sneezing"),
    ("Flu", "Sneezing"),
]


def build_model():
    model = BayesNet(EDGES)
    cpd_flu = TabularCPD("Flu", 2, [[0.9], [0.1]], state_names={"Flu": STATES})
    cpd_allergy = TabularCPD("Allergy", 2, [[0.8], [0.2]], state_names={"Allergy": STATES})
    cpd_fever = TabularCPD(
        "Fever", 2,
        [[0.95, 0.2], [0.05, 0.8]],
        evidence=["Flu"], evidence_card=[2],
        state_names={"Fever": STATES, "Flu": STATES},
    )
    cpd_cough = TabularCPD(
        "Cough", 2,
        [[0.95, 0.4, 0.3, 0.1], [0.05, 0.6, 0.7, 0.9]],
        evidence=["Flu", "Allergy"], evidence_card=[2, 2],
        state_names={"Cough": STATES, "Flu": STATES, "Allergy": STATES},
    )
    cpd_sneezing = TabularCPD(
        "Sneezing", 2,
        [[0.95, 0.7, 0.2, 0.15], [0.05, 0.3, 0.8, 0.85]],
        evidence=["Allergy", "Flu"], evidence_card=[2, 2],
        state_names={"Sneezing": STATES, "Allergy": STATES, "Flu": STATES},
    )
    model.add_cpds(cpd_flu, cpd_allergy, cpd_fever, cpd_cough, cpd_sneezing)
    model.check_model()
    return model


MODEL = build_model()
ENGINE = VariableElimination(MODEL)


def posterior(variable, evidence):
    factor = ENGINE.query(variables=[variable], evidence=evidence or None, show_progress=False)
    names = factor.state_names[variable]
    return {name: float(value) for name, value in zip(names, factor.values)}


def cpd_tables():
    tables = []
    for cpd in MODEL.get_cpds():
        tables.append({
            "variable": cpd.variable,
            "parents": [p for p in cpd.variables if p != cpd.variable],
            "values": [[round(float(x), 3) for x in row] for row in cpd.get_values()],
        })
    return tables


@app.route("/")
def index():
    return render_template("index.html", variables=list(LABELS), edges=EDGES)


@app.route("/cpds")
def cpds():
    return jsonify(cpd_tables())


@app.route("/infer", methods=["POST"])
def infer():
    data = request.get_json()
    evidence = {k: v for k, v in data.get("evidence", {}).items() if v in STATES}
    results = {}
    for variable in LABELS:
        if variable not in evidence:
            results[variable] = posterior(variable, evidence)
    return jsonify({"evidence": evidence, "posterior": results})


if __name__ == "__main__":
    app.run(debug=True)
