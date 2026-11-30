import time
from collections import deque

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

REGIONS = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}
COLOR_NAMES = ["Red", "Green", "Blue", "Yellow"]
NODE_LIMIT = 150000


class LimitReached(Exception):
    pass


def queens_problem(n):
    variables = list(range(n))
    domains = {v: list(range(n)) for v in variables}
    neighbors = {v: [u for u in variables if u != v] for v in variables}

    def consistent(x, a, y, b):
        return a != b and abs(a - b) != abs(x - y)

    return variables, domains, neighbors, consistent


def map_problem(colors):
    variables = list(REGIONS)
    domains = {v: list(range(colors)) for v in variables}
    neighbors = {v: list(REGIONS[v]) for v in variables}

    def consistent(x, a, y, b):
        return a != b

    return variables, domains, neighbors, consistent


def revise(domains, x, y, consistent):
    removed = False
    for a in list(domains[x]):
        if not any(consistent(x, a, y, b) for b in domains[y]):
            domains[x].remove(a)
            removed = True
    return removed


def ac3(domains, neighbors, consistent):
    queue = deque((x, y) for x in domains for y in neighbors[x])
    while queue:
        x, y = queue.popleft()
        if revise(domains, x, y, consistent):
            if not domains[x]:
                return False
            for z in neighbors[x]:
                if z != y:
                    queue.append((z, x))
    return True


def solve(problem, use_mrv, use_fc, use_ac3):
    variables, base_domains, neighbors, consistent = problem
    domains = {v: list(d) for v, d in base_domains.items()}
    stats = {"assignments": 0, "backtracks": 0}
    began = time.perf_counter()

    def legal_values(var, assignment, current):
        return [
            val for val in current[var]
            if all(consistent(var, val, other, assignment[other]) for other in neighbors[var] if other in assignment)
        ]

    def select(assignment, current):
        free = [v for v in variables if v not in assignment]
        if not use_mrv:
            return free[0]
        return min(free, key=lambda v: (len(legal_values(v, assignment, current)), -len(neighbors[v])))

    def backtrack(assignment, current):
        if len(assignment) == len(variables):
            return assignment
        var = select(assignment, current)
        for val in legal_values(var, assignment, current):
            stats["assignments"] += 1
            if stats["assignments"] > NODE_LIMIT:
                raise LimitReached()
            assignment[var] = val
            next_domains = {k: list(d) for k, d in current.items()}
            next_domains[var] = [val]
            ok = True
            if use_fc:
                for other in neighbors[var]:
                    if other not in assignment:
                        next_domains[other] = [b for b in next_domains[other] if consistent(var, val, other, b)]
                        if not next_domains[other]:
                            ok = False
                            break
            if ok:
                result = backtrack(assignment, next_domains)
                if result:
                    return result
            del assignment[var]
            stats["backtracks"] += 1
        return None

    solution = None
    limit_hit = False
    try:
        if use_ac3 and not ac3(domains, neighbors, consistent):
            solution = None
        else:
            solution = backtrack({}, domains)
    except LimitReached:
        limit_hit = True
    stats["time_ms"] = round((time.perf_counter() - began) * 1000, 2)
    stats["solved"] = solution is not None
    stats["limit"] = limit_hit
    return solution, stats


CONFIGS = [
    ("Plain backtracking", False, False, False),
    ("Backtracking + MRV", True, False, False),
    ("Backtracking + Forward checking", False, True, False),
    ("MRV + Forward checking", True, True, False),
    ("AC-3 + MRV + Forward checking", True, True, True),
]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/solve", methods=["POST"])
def run():
    data = request.get_json()
    kind = data.get("problem")
    if kind == "queens":
        n = max(4, min(int(data.get("n", 8)), 40))
        problem = queens_problem(n)
    else:
        colors = max(1, min(int(data.get("colors", 3)), 4))
        problem = map_problem(colors)
    rows = []
    best = None
    for name, mrv, fc, arc in CONFIGS:
        solution, stats = solve(problem, mrv, fc, arc)
        stats["name"] = name
        rows.append(stats)
        if solution and best is None:
            best = solution
    payload = {"rows": rows, "kind": kind}
    if kind == "queens":
        payload["n"] = n
        payload["solution"] = [best[i] for i in range(n)] if best else None
    else:
        payload["solution"] = {k: COLOR_NAMES[v] for k, v in best.items()} if best else None
        payload["edges"] = REGIONS
    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True)
