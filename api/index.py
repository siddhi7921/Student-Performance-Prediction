import csv
from http.server import BaseHTTPRequestHandler
import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT_DIR, "student_data.csv")


def _solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        div = M[col][col] or 1e-12
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_model():
    rows = []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((
                float(row["hours_studied"]),
                float(row["attendance"]),
                float(row["previous_score"]),
                float(row["final_result"]),
            ))
    X = [[1.0, h, a, p] for h, a, p, _ in rows]
    y = [r for _, _, _, r in rows]
    XtX = [[sum(X[i][r] * X[i][c] for i in range(len(X))) for c in range(4)] for r in range(4)]
    Xty = [sum(X[i][r] * y[i] for i in range(len(X))) for r in range(4)]
    weights = _solve_linear(XtX, Xty)
    preds = [sum(weights[j] * X[i][j] for j in range(4)) for i in range(len(X))]
    y_mean = sum(y) / len(y)
    ss_res = sum((y[i] - preds[i]) ** 2 for i in range(len(y)))
    ss_tot = sum((y[i] - y_mean) ** 2 for i in range(len(y)))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot else 1.0
    mse = ss_res / len(y)
    return weights, round(r2, 4), round(mse, 4), len(rows)


WEIGHTS, R2_SCORE, MSE_SCORE, ROW_COUNT = fit_model()


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "status": "ok",
            "samples": ROW_COUNT,
            "r2": R2_SCORE,
            "mse": MSE_SCORE,
        }).encode())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}
        hours = float(body.get("hours_studied", 5.0))
        attendance = float(body.get("attendance", 80.0))
        prev = float(body.get("previous_score", 70.0))
        pred = WEIGHTS[0] + WEIGHTS[1] * hours + WEIGHTS[2] * attendance + WEIGHTS[3] * prev
        score = round(max(0.0, min(100.0, pred)), 2)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "predicted_score": score,
            "outcome": "Pass" if score >= 40 else "Needs Guidance",
            "r2": R2_SCORE,
            "mse": MSE_SCORE,
        }).encode())
