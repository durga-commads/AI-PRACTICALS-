import heapq
import itertools
import random
import time

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DEFAULT_GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def parse_state(text):
    state = tuple(int(c) for c in text if c.isdigit())
    if sorted(state) != list(range(9)):
        raise ValueError("Each digit from 0 to 8 must appear exactly once")
    return state


def inversions(state):
    tiles = [t for t in state if t]
    return sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])


def is_solvable(start, goal):
    return inversions(start) % 2 == inversions(goal) % 2


def h_zero(state, goal):
    return 0


def h_misplaced(state, goal):
    return sum(1 for a, b in zip(state, goal) if a and a != b)


def h_manhattan(state, goal):
    position = {tile: i for i, tile in enumerate(goal)}
    total = 0
    for i, tile in enumerate(state):
        if tile:
            j = position[tile]
            total += abs(i // 3 - j // 3) + abs(i % 3 - j % 3)
    return total


def h_weighted(state, goal):
    return 2 * h_manhattan(state, goal)


HEURISTICS = [
    ("No heuristic (h = 0)", h_zero, "Admissible"),
    ("Misplaced tiles", h_misplaced, "Admissible"),
    ("Manhattan distance", h_manhattan, "Admissible"),
    ("2 x Manhattan distance", h_weighted, "Not admissible"),
]


def neighbors(state):
    blank = state.index(0)
    row, col = divmod(blank, 3)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = row + dr, col + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            target = nr * 3 + nc
            nxt = list(state)
            nxt[blank], nxt[target] = nxt[target], nxt[blank]
            yield tuple(nxt)


def a_star(start, goal, heuristic, limit=250000):
    began = time.perf_counter()
    tie = itertools.count()
    frontier = [(heuristic(start, goal), next(tie), 0, start)]
    best_cost = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0
    while frontier:
        _, _, cost, state = heapq.heappop(frontier)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        if state == goal:
            path = []
            node = state
            while node is not None:
                path.append(list(node))
                node = parent[node]
            path.reverse()
            return {
                "solved": True,
                "moves": len(path) - 1,
                "expanded": expanded,
                "generated": len(best_cost),
                "time_ms": round((time.perf_counter() - began) * 1000, 2),
                "path": path,
            }
        if expanded >= limit:
            break
        for nxt in neighbors(state):
            new_cost = cost + 1
            if new_cost < best_cost.get(nxt, 10 ** 9):
                best_cost[nxt] = new_cost
                parent[nxt] = state
                heapq.heappush(frontier, (new_cost + heuristic(nxt, goal), next(tie), new_cost, nxt))
    return {
        "solved": False,
        "moves": None,
        "expanded": expanded,
        "generated": len(best_cost),
        "time_ms": round((time.perf_counter() - began) * 1000, 2),
        "path": [],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/shuffle")
def shuffle():
    state = DEFAULT_GOAL
    previous = None
    for _ in range(random.randint(18, 30)):
        options = [n for n in neighbors(state) if n != previous]
        previous = state
        state = random.choice(options)
    return jsonify({"state": " ".join(map(str, state))})


@app.route("/solve", methods=["POST"])
def solve():
    data = request.get_json()
    try:
        start = parse_state(data.get("start", ""))
        goal = parse_state(data.get("goal", ""))
    except ValueError as error:
        return jsonify({"error": str(error)})
    if not is_solvable(start, goal):
        return jsonify({"error": "This start state cannot reach the goal state (unsolvable puzzle)"})
    results = []
    for name, function, kind in HEURISTICS:
        result = a_star(start, goal, function)
        result["name"] = name
        result["kind"] = kind
        results.append(result)
    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=True)
