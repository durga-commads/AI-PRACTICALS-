from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DEFAULT_INITIAL = """ontable A
ontable B
on C A
clear C
clear B
handempty"""

DEFAULT_GOAL = """on A B
on B C"""

MAX_STEPS = 3000


def parse_predicates(text):
    predicates = set()
    for line in text.splitlines():
        parts = line.strip().split()
        if parts:
            predicates.add((parts[0].lower(),) + tuple(p.upper() for p in parts[1:]))
    return predicates


def format_predicate(predicate):
    return predicate[0] + "(" + ", ".join(predicate[1:]) + ")"


def format_action(action):
    return action[0] + "(" + ", ".join(action[1:]) + ")"


def preconditions(action):
    name = action[0]
    if name == "pickup":
        x = action[1]
        return [("clear", x), ("ontable", x), ("handempty",)]
    if name == "putdown":
        x = action[1]
        return [("holding", x)]
    if name == "stack":
        x, y = action[1], action[2]
        return [("clear", y), ("holding", x)]
    x, y = action[1], action[2]
    return [("on", x, y), ("clear", x), ("handempty",)]


def effects(action):
    name = action[0]
    if name == "pickup":
        x = action[1]
        return {("holding", x)}, {("ontable", x), ("clear", x), ("handempty",)}
    if name == "putdown":
        x = action[1]
        return {("ontable", x), ("clear", x), ("handempty",)}, {("holding", x)}
    if name == "stack":
        x, y = action[1], action[2]
        return {("on", x, y), ("clear", x), ("handempty",)}, {("holding", x), ("clear", y)}
    x, y = action[1], action[2]
    return {("holding", x), ("clear", y)}, {("on", x, y), ("clear", x), ("handempty",)}


def achiever(goal, state):
    kind = goal[0]
    if kind == "on":
        return ("stack", goal[1], goal[2])
    if kind == "ontable":
        return ("putdown", goal[1])
    if kind == "clear":
        for predicate in sorted(state):
            if predicate[0] == "on" and predicate[2] == goal[1]:
                return ("unstack", predicate[1], goal[1])
        return None
    if kind == "holding":
        x = goal[1]
        if ("ontable", x) in state:
            return ("pickup", x)
        for predicate in sorted(state):
            if predicate[0] == "on" and predicate[1] == x:
                return ("unstack", x, predicate[2])
        return None
    if kind == "handempty":
        for predicate in sorted(state):
            if predicate[0] == "holding":
                return ("putdown", predicate[1])
        return None
    return None


def goal_stack_plan(initial, goal):
    state = set(initial)
    stack = [("conj", tuple(sorted(goal)))]
    for predicate in sorted(goal, reverse=True):
        stack.append(("goal", predicate))
    plan = []
    trace = []
    steps = 0
    while stack:
        steps += 1
        if steps > MAX_STEPS:
            raise ValueError("Planner stopped: no plan found within the step limit")
        kind, item = stack.pop()
        if kind == "conj":
            missing = [g for g in item if g not in state]
            if missing:
                stack.append((kind, item))
                for predicate in sorted(missing, reverse=True):
                    stack.append(("goal", predicate))
        elif kind == "goal":
            if item in state:
                continue
            action = achiever(item, state)
            if action is None:
                raise ValueError("No operator can achieve " + format_predicate(item))
            needs = preconditions(action)
            stack.append(("action", action))
            stack.append(("conj", tuple(sorted(needs))))
            for predicate in reversed(needs):
                stack.append(("goal", predicate))
        else:
            needs = preconditions(item)
            if not all(p in state for p in needs):
                stack.append(("action", item))
                stack.append(("conj", tuple(sorted(needs))))
                for predicate in reversed(needs):
                    stack.append(("goal", predicate))
                continue
            add, delete = effects(item)
            state = (state - delete) | add
            plan.append((item, set(state)))
    return plan, state


def towers(state):
    blocks = set()
    for predicate in state:
        blocks.update(predicate[1:])
    on_top = {}
    for predicate in state:
        if predicate[0] == "on":
            on_top[predicate[2]] = predicate[1]
    result = []
    for predicate in sorted(state):
        if predicate[0] == "ontable":
            tower = [predicate[1]]
            while tower[-1] in on_top:
                tower.append(on_top[tower[-1]])
            result.append(tower)
    holding = None
    for predicate in state:
        if predicate[0] == "holding":
            holding = predicate[1]
    return {"towers": result, "holding": holding}


@app.route("/")
def index():
    return render_template("index.html", initial=DEFAULT_INITIAL, goal=DEFAULT_GOAL)


@app.route("/plan", methods=["POST"])
def plan():
    data = request.get_json()
    initial = parse_predicates(data.get("initial", ""))
    goal = parse_predicates(data.get("goal", ""))
    if not initial or not goal:
        return jsonify({"error": "Initial state and goal state cannot be empty"})
    try:
        steps, final_state = goal_stack_plan(initial, goal)
    except ValueError as error:
        return jsonify({"error": str(error)})
    if not all(g in final_state for g in goal):
        return jsonify({"error": "The planner could not satisfy every goal"})
    return jsonify({
        "initial": towers(initial),
        "steps": [{"action": format_action(a), "view": towers(s)} for a, s in steps],
        "length": len(steps),
    })


if __name__ == "__main__":
    app.run(debug=True)
