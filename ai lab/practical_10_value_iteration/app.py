from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

ROWS = 3
COLS = 4
WALLS = {(1, 1)}
TERMINALS = {(0, 3): "plus", (1, 3): "minus"}
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
LEFT_OF = {"U": "L", "L": "D", "D": "R", "R": "U"}
RIGHT_OF = {"U": "R", "R": "D", "D": "L", "L": "U"}
ARROWS = {"U": "\u2191", "D": "\u2193", "L": "\u2190", "R": "\u2192"}
STATES = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS]


def step(state, action):
    dr, dc = MOVES[action]
    nxt = (state[0] + dr, state[1] + dc)
    if not (0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS) or nxt in WALLS:
        return state
    return nxt


def q_value(values, state, action, gamma, noise, reward):
    outcomes = [(1 - 2 * noise, action), (noise, LEFT_OF[action]), (noise, RIGHT_OF[action])]
    return sum(p * (reward + gamma * values[step(state, a)]) for p, a in outcomes)


def best_action(values, state, gamma, noise, reward):
    return max(MOVES, key=lambda a: q_value(values, state, a, gamma, noise, reward))


def initial_values(plus, minus):
    values = {s: 0.0 for s in STATES}
    for s, kind in TERMINALS.items():
        values[s] = plus if kind == "plus" else minus
    return values


def value_iteration(gamma, noise, reward, plus, minus, theta, max_iter):
    values = initial_values(plus, minus)
    history = []
    iterations = 0
    for iterations in range(1, max_iter + 1):
        delta = 0.0
        updated = dict(values)
        for s in STATES:
            if s in TERMINALS:
                continue
            best = max(q_value(values, s, a, gamma, noise, reward) for a in MOVES)
            delta = max(delta, abs(best - values[s]))
            updated[s] = best
        values = updated
        history.append(round(delta, 6))
        if delta < theta:
            break
    policy = {s: best_action(values, s, gamma, noise, reward) for s in STATES if s not in TERMINALS}
    return values, policy, iterations, history


def policy_iteration(gamma, noise, reward, plus, minus, theta, max_iter):
    values = initial_values(plus, minus)
    policy = {s: "U" for s in STATES if s not in TERMINALS}
    rounds = 0
    history = []
    while rounds < max_iter:
        rounds += 1
        for _ in range(500):
            delta = 0.0
            updated = dict(values)
            for s in policy:
                new = q_value(values, s, policy[s], gamma, noise, reward)
                delta = max(delta, abs(new - values[s]))
                updated[s] = new
            values = updated
            if delta < theta:
                break
        changed = 0
        for s in policy:
            choice = best_action(values, s, gamma, noise, reward)
            if q_value(values, s, choice, gamma, noise, reward) > q_value(values, s, policy[s], gamma, noise, reward) + 1e-12:
                policy[s] = choice
                changed += 1
        history.append(changed)
        if changed == 0:
            break
    return values, policy, rounds, history


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/solve", methods=["POST"])
def solve():
    data = request.get_json()
    try:
        gamma = float(data.get("gamma", 0.9))
        noise = float(data.get("noise", 0.1))
        reward = float(data.get("reward", -0.04))
        plus = float(data.get("plus", 1))
        minus = float(data.get("minus", -1))
        theta = float(data.get("theta", 1e-4))
        max_iter = int(data.get("max_iter", 1000))
    except (TypeError, ValueError):
        return jsonify({"error": "All parameters must be numbers"})
    if not (0 <= gamma <= 1) or not (0 <= noise <= 0.5) or max_iter < 1:
        return jsonify({"error": "Use 0 <= gamma <= 1, 0 <= noise <= 0.5 and at least 1 iteration"})
    method = data.get("method", "value")
    runner = value_iteration if method == "value" else policy_iteration
    values, policy, iterations, history = runner(gamma, noise, reward, plus, minus, theta, max_iter)
    cells = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if (r, c) in WALLS:
                row.append({"type": "wall"})
            elif (r, c) in TERMINALS:
                row.append({"type": TERMINALS[(r, c)], "value": round(values[(r, c)], 3)})
            else:
                row.append({"type": "state", "value": round(values[(r, c)], 3), "arrow": ARROWS[policy[(r, c)]]})
        cells.append(row)
    return jsonify({"cells": cells, "iterations": iterations, "history": history, "method": method})


if __name__ == "__main__":
    app.run(debug=True)
