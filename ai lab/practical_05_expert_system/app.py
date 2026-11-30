from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

SYMPTOMS = {
    "fever": "Fever",
    "high_fever": "High fever (above 39 C)",
    "cough": "Cough",
    "dry_cough": "Dry cough",
    "sore_throat": "Sore throat",
    "runny_nose": "Runny nose",
    "sneezing": "Sneezing",
    "itchy_eyes": "Itchy eyes",
    "headache": "Headache",
    "light_sensitivity": "Sensitivity to light",
    "nausea": "Nausea",
    "body_ache": "Body ache",
    "fatigue": "Fatigue",
    "loss_of_smell": "Loss of smell or taste",
    "shortness_of_breath": "Shortness of breath",
}

RULES = [
    ("R1", ["fever", "cough"], "respiratory_infection"),
    ("R2", ["runny_nose", "sneezing"], "nasal_congestion"),
    ("R3", ["respiratory_infection", "body_ache", "fatigue"], "flu"),
    ("R4", ["nasal_congestion", "sore_throat"], "common_cold"),
    ("R5", ["nasal_congestion", "itchy_eyes"], "allergy"),
    ("R6", ["headache", "light_sensitivity", "nausea"], "migraine"),
    ("R7", ["respiratory_infection", "loss_of_smell", "high_fever"], "covid_suspected"),
    ("R8", ["respiratory_infection", "shortness_of_breath"], "seek_medical_attention"),
    ("R9", ["flu"], "advice_rest_fluids_and_paracetamol"),
    ("R10", ["common_cold"], "advice_rest_and_warm_fluids"),
    ("R11", ["allergy"], "advice_avoid_allergen_and_take_antihistamine"),
    ("R12", ["migraine"], "advice_rest_in_dark_quiet_room"),
    ("R13", ["covid_suspected"], "advice_get_tested_and_isolate"),
    ("R14", ["seek_medical_attention"], "advice_consult_doctor_immediately"),
]

DIAGNOSES = ["flu", "common_cold", "allergy", "migraine", "covid_suspected", "seek_medical_attention"]


def pretty(name):
    return SYMPTOMS.get(name, name.replace("advice_", "").replace("_", " ").capitalize())


def forward_chain(facts):
    known = set(facts)
    trace = []
    changed = True
    while changed:
        changed = False
        for rule_id, conditions, conclusion in RULES:
            if conclusion not in known and all(c in known for c in conditions):
                known.add(conclusion)
                trace.append({
                    "rule": rule_id,
                    "if": [pretty(c) for c in conditions],
                    "then": pretty(conclusion),
                })
                changed = True
    return known, trace


def backward_chain(goal, facts, visiting=None):
    visiting = visiting or set()
    if goal in facts:
        return {"goal": pretty(goal), "status": "given", "rule": None, "children": []}
    if goal in visiting:
        return {"goal": pretty(goal), "status": "unproven", "rule": None, "children": []}
    candidates = [r for r in RULES if r[2] == goal]
    if not candidates:
        return {"goal": pretty(goal), "status": "unproven", "rule": None, "children": []}
    best = None
    for rule_id, conditions, _ in candidates:
        children = [backward_chain(c, facts, visiting | {goal}) for c in conditions]
        proven = all(child["status"] != "unproven" for child in children)
        node = {
            "goal": pretty(goal),
            "status": "proven" if proven else "unproven",
            "rule": rule_id,
            "children": children,
        }
        if proven:
            return node
        if best is None:
            best = node
    return best


@app.route("/")
def index():
    goals = [(g, pretty(g)) for g in DIAGNOSES]
    return render_template("index.html", symptoms=SYMPTOMS, goals=goals)


@app.route("/diagnose", methods=["POST"])
def diagnose():
    facts = set(request.get_json().get("facts", []))
    known, trace = forward_chain(facts)
    return jsonify({
        "diagnoses": [pretty(d) for d in DIAGNOSES if d in known],
        "advice": [pretty(k) for k in sorted(known) if k.startswith("advice_")],
        "trace": trace,
    })


@app.route("/prove", methods=["POST"])
def prove():
    data = request.get_json()
    facts = set(data.get("facts", []))
    return jsonify(backward_chain(data.get("goal"), facts))


if __name__ == "__main__":
    app.run(debug=True)
