import time

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
AI = "O"
HUMAN = "X"


def winner(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    if all(board):
        return "draw"
    return None


def score_of(result, depth):
    if result == AI:
        return 10 - depth
    if result == HUMAN:
        return depth - 10
    return 0


def minimax(board, turn, depth, counter):
    counter[0] += 1
    result = winner(board)
    if result:
        return score_of(result, depth)
    if turn == AI:
        best = -100
        for i in range(9):
            if not board[i]:
                board[i] = AI
                best = max(best, minimax(board, HUMAN, depth + 1, counter))
                board[i] = ""
        return best
    best = 100
    for i in range(9):
        if not board[i]:
            board[i] = HUMAN
            best = min(best, minimax(board, AI, depth + 1, counter))
            board[i] = ""
    return best


def alphabeta(board, turn, depth, alpha, beta, counter):
    counter[0] += 1
    result = winner(board)
    if result:
        return score_of(result, depth)
    if turn == AI:
        best = -100
        for i in range(9):
            if not board[i]:
                board[i] = AI
                best = max(best, alphabeta(board, HUMAN, depth + 1, alpha, beta, counter))
                board[i] = ""
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        return best
    best = 100
    for i in range(9):
        if not board[i]:
            board[i] = HUMAN
            best = min(best, alphabeta(board, AI, depth + 1, alpha, beta, counter))
            board[i] = ""
            beta = min(beta, best)
            if alpha >= beta:
                break
    return best


def choose(board, algorithm):
    counter = [0]
    began = time.perf_counter()
    best_value = -1000
    best_move = None
    for i in range(9):
        if not board[i]:
            board[i] = AI
            if algorithm == "minimax":
                value = minimax(board, HUMAN, 1, counter)
            else:
                value = alphabeta(board, HUMAN, 1, -1000, 1000, counter)
            board[i] = ""
            if value > best_value:
                best_value = value
                best_move = i
    elapsed = round((time.perf_counter() - began) * 1000, 2)
    return best_move, counter[0], elapsed


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/move", methods=["POST"])
def move():
    data = request.get_json()
    board = data.get("board", [""] * 9)
    algorithm = data.get("algorithm", "alphabeta")
    if len(board) != 9 or any(c not in ("", "X", "O") for c in board):
        return jsonify({"error": "Invalid board"})
    result = winner(board)
    stats = None
    if not result:
        other = "alphabeta" if algorithm == "minimax" else "minimax"
        chosen, nodes, elapsed = choose(board, algorithm)
        _, other_nodes, other_elapsed = choose(board, other)
        board[chosen] = AI
        stats = {
            "algorithm": algorithm,
            "move": chosen,
            "nodes": nodes,
            "time_ms": elapsed,
            "other_algorithm": other,
            "other_nodes": other_nodes,
            "other_time_ms": other_elapsed,
        }
        result = winner(board)
    return jsonify({"board": board, "winner": result, "stats": stats})


if __name__ == "__main__":
    app.run(debug=True)
