import itertools
import re

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DEFAULT_KB = """Rain -> WetGround
Sprinkler -> WetGround
WetGround -> Slippery
Slippery & Careless -> Accident
Accident -> Injury | PropertyDamage
Rain
Careless"""

DEFAULT_QUERY = "Injury | PropertyDamage"

TOKEN = re.compile(r"\s*(<->|->|[~!&|()]|[A-Za-z_][A-Za-z0-9_]*)")
MAX_CLAUSES = 4000


def tokenize(text):
    tokens = []
    position = 0
    text = text.strip()
    while position < len(text):
        match = TOKEN.match(text, position)
        if not match:
            raise ValueError("Unexpected character near '" + text[position:position + 5] + "'")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.index = 0

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self):
        token = self.peek()
        self.index += 1
        return token

    def parse(self):
        node = self.iff()
        if self.peek() is not None:
            raise ValueError("Unexpected token '" + self.peek() + "'")
        return node

    def iff(self):
        node = self.imp()
        while self.peek() == "<->":
            self.take()
            node = ("iff", node, self.imp())
        return node

    def imp(self):
        node = self.disj()
        if self.peek() == "->":
            self.take()
            return ("imp", node, self.imp())
        return node

    def disj(self):
        node = self.conj()
        while self.peek() == "|":
            self.take()
            node = ("or", node, self.conj())
        return node

    def conj(self):
        node = self.neg()
        while self.peek() == "&":
            self.take()
            node = ("and", node, self.neg())
        return node

    def neg(self):
        token = self.peek()
        if token in ("~", "!"):
            self.take()
            return ("not", self.neg())
        if token == "(":
            self.take()
            node = self.iff()
            if self.take() != ")":
                raise ValueError("Missing closing parenthesis")
            return node
        if token is None or not re.match(r"[A-Za-z_]", token):
            raise ValueError("Expected a proposition")
        self.take()
        return ("var", token)


def parse(text):
    return Parser(tokenize(text)).parse()


def nnf(node, negate=False):
    kind = node[0]
    if kind == "var":
        return ("not", node) if negate else node
    if kind == "not":
        return nnf(node[1], not negate)
    if kind == "and":
        return ("or" if negate else "and", nnf(node[1], negate), nnf(node[2], negate))
    if kind == "or":
        return ("and" if negate else "or", nnf(node[1], negate), nnf(node[2], negate))
    if kind == "imp":
        return nnf(("or", ("not", node[1]), node[2]), negate)
    return nnf(("and", ("imp", node[1], node[2]), ("imp", node[2], node[1])), negate)


def to_clauses(node):
    kind = node[0]
    if kind == "and":
        return to_clauses(node[1]) + to_clauses(node[2])
    if kind == "or":
        return [a | b for a in to_clauses(node[1]) for b in to_clauses(node[2])]
    if kind == "var":
        return [frozenset([node[1]])]
    return [frozenset(["~" + node[1][1]])]


def negate_literal(literal):
    return literal[1:] if literal.startswith("~") else "~" + literal


def is_tautology(clause):
    return any(negate_literal(l) in clause for l in clause)


def cnf(node):
    return [c for c in to_clauses(nnf(node)) if not is_tautology(c)]


def show(clause):
    return "{" + ", ".join(sorted(clause, key=lambda l: l.lstrip("~"))) + "}" if clause else "{ } (empty clause)"


def resolution(clauses, source):
    known = list(dict.fromkeys(clauses))
    seen = set(known)
    parents = {}
    empty = frozenset()
    if empty in seen:
        return True, empty, parents
    while True:
        fresh = []
        for i in range(len(known)):
            for j in range(i):
                a, b = known[i], known[j]
                for literal in a:
                    opposite = negate_literal(literal)
                    if opposite in b:
                        resolvent = (a - {literal}) | (b - {opposite})
                        if is_tautology(resolvent) or resolvent in seen:
                            continue
                        seen.add(resolvent)
                        parents[resolvent] = (a, b, literal.lstrip("~"))
                        fresh.append(resolvent)
                        if not resolvent:
                            return True, resolvent, parents
        if not fresh or len(seen) > MAX_CLAUSES:
            return False, None, parents
        known.extend(fresh)


def extract_proof(empty, parents, source):
    order = []
    visited = set()

    def visit(clause):
        if clause in visited:
            return
        visited.add(clause)
        if clause in parents:
            visit(parents[clause][0])
            visit(parents[clause][1])
        order.append(clause)

    visit(empty)
    numbering = {c: i + 1 for i, c in enumerate(order)}
    steps = []
    for clause in order:
        if clause in parents:
            a, b, symbol = parents[clause]
            how = "Resolve (" + str(numbering[a]) + ") and (" + str(numbering[b]) + ") on " + symbol
        else:
            how = source.get(clause, "Given")
        steps.append({"id": numbering[clause], "clause": show(clause), "how": how})
    return steps


def variables_of(node, found):
    if node[0] == "var":
        found.add(node[1])
    else:
        for child in node[1:]:
            variables_of(child, found)


def evaluate(node, model):
    kind = node[0]
    if kind == "var":
        return model[node[1]]
    if kind == "not":
        return not evaluate(node[1], model)
    if kind == "and":
        return evaluate(node[1], model) and evaluate(node[2], model)
    if kind == "or":
        return evaluate(node[1], model) or evaluate(node[2], model)
    if kind == "imp":
        return (not evaluate(node[1], model)) or evaluate(node[2], model)
    return evaluate(node[1], model) == evaluate(node[2], model)


def truth_table_entails(formulas, query):
    symbols = set()
    for f in formulas + [query]:
        variables_of(f, symbols)
    symbols = sorted(symbols)
    if len(symbols) > 14:
        return None, None
    models = 0
    for values in itertools.product([False, True], repeat=len(symbols)):
        model = dict(zip(symbols, values))
        if all(evaluate(f, model) for f in formulas):
            models += 1
            if not evaluate(query, model):
                return False, models
    return True, models


@app.route("/")
def index():
    return render_template("index.html", kb=DEFAULT_KB, query=DEFAULT_QUERY)


@app.route("/infer", methods=["POST"])
def infer():
    data = request.get_json()
    lines = [l.strip() for l in data.get("kb", "").splitlines() if l.strip() and not l.strip().startswith("#")]
    query_text = data.get("query", "").strip()
    if not lines or not query_text:
        return jsonify({"error": "Knowledge base and query cannot be empty"})
    try:
        formulas = [parse(l) for l in lines]
        query = parse(query_text)
    except ValueError as error:
        return jsonify({"error": str(error)})
    clauses = []
    source = {}
    for text, formula in zip(lines, formulas):
        for clause in cnf(formula):
            clauses.append(clause)
            source.setdefault(clause, "From KB: " + text)
    for clause in cnf(("not", query)):
        clauses.append(clause)
        source.setdefault(clause, "Negated query: ~(" + query_text + ")")
    proved, empty, parents = resolution(clauses, source)
    table, models = truth_table_entails(formulas, query)
    return jsonify({
        "entailed": proved,
        "clauses": [{"clause": show(c), "source": source[c]} for c in dict.fromkeys(clauses)],
        "proof": extract_proof(empty, parents, source) if proved else [],
        "truth_table": table,
        "kb_models": models,
    })


if __name__ == "__main__":
    app.run(debug=True)
