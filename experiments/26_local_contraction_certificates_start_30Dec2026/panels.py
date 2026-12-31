"""Prepare the four small rounded Gram problems from pinned JudgeBench outputs."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

REV = "e2c52c284e735e139b3daa61c206ee208f36c461"
# Same family inference as Experiment 19, without its downloader or cache side effects.
def infer_model_family(name: str) -> str:
    low = name.lower()
    if "beaver" in low or "pku-alignment" in low:
        return "PKU-Beaver"
    if "openassistant" in low or "oasst" in low:
        return "OpenAssistant"
    if "skywork" in low:
        return "Skywork"
    if "armorm" in low:
        return "ArmoRM"
    if "nemotron" in low or "nvidia" in low or "helpsteer" in low:
        return "Nvidia-Nemotron"
    if "internlm" in low:
        return "InternLM"
    if "qwen" in low:
        return "Qwen"
    if "gemma" in low:
        return "Gemma"
    if "llama-3" in low or "llama3" in low or "llama_3" in low:
        return "Llama-3"
    if "llama-2" in low or "llama2" in low:
        return "Llama-2"
    if "mistral" in low or "mixtral" in low or "zephyr" in low:
        return "Mistral"
    if "deberta" in low:
        return "DeBERTa"
    if "starling" in low:
        return "Starling"
    if "tulu" in low or "allenai" in low:
        return "AllenAI-Tulu"
    if "pythia" in low:
        return "Pythia"
    if "eurus" in low:
        return "Eurus"
    if "glm" in low:
        return "GLM"
    if "yi-" in low or "/yi" in low:
        return "Yi"
    if "deepseek" in low:
        return "DeepSeek"
    if "claude" in low:
        return "Claude"
    if "gpt-4" in low or "o1-" in low:
        return "OpenAI"
    if "gemini" in low:
        return "Gemini"
    return name.split("/")[0] if "/" in name else "Other"


def load_scores(folder, tag):
    """Experiment 19 parser. Align to first-file pair order, reverse the second vote."""
    files = sorted(folder.glob(f"dataset=judgebench,response_model={tag},*.jsonl"))
    families, columns = [], []
    for file in files:
        name = re.search(r"judge_name=([^,]+),judge_model=(.+)\.jsonl$", file.name)
        families.append(infer_model_family(name[2] if name else file.stem))
        scores = {}
        with file.open() as stream:
            for line in stream:
                rec = json.loads(line)
                votes = [(1 if i == 0 else -1) * {"A>B": 1, "B>A": -1}.get(j["decision"], 0)
                         for i, j in enumerate(rec.get("judgments", [])) if isinstance(j, dict)]
                scores[rec["pair_id"]] = sum(votes) / len(votes) if votes else 0.
        if not columns:
            order = list(scores)
        columns.append([scores[key] for key in order])
    return np.array(columns).T, families


def panels(folder):
    for name, tag, shape, copies, seed in (
        ("GPT-4o", "gpt-4o-2024-05-13", (350, 33), 24, 5102),
        ("Claude-3.5", "claude-3-5-sonnet-20240620", (270, 5), 12, 5103),
    ):
        X, fam = load_scores(folder, tag)
        if X.shape != shape:
            raise ValueError((tag, X.shape))
        yield name, "Clean", X
        core = sorted(fam.index(f) for f in sorted(set(fam))[:12]) if copies == 24 else list(range(5))
        b = -X[:, core[0]]
        b = (b - b.mean()) / b.std()
        noise = np.random.default_rng(seed).standard_normal((len(b), copies))
        yield name, "Flood rho=0.90", np.column_stack((X[:, core], b[:, None] + np.sqrt((1-.9)/.9)*noise))


def step(G, pilot, w, clip=.96):
    """Binary64 implementation. The interval verifier differentiates this map independently."""
    def norm(x):
        return x / np.sqrt(x @ G @ x)

    x = norm(w)
    h = G @ x
    a = np.clip(h, -clip, clip)
    E = G - np.outer(h, a) - np.outer(a, h) + np.outer(a, a)
    R = E / np.sqrt(np.outer(E.diagonal(), E.diagonal()))
    mass = np.maximum((R**6).sum(axis=1), (abs(G) > .985).sum(axis=1))
    v = a / ((.25 + .75 * np.maximum(.1, 1-a*a)) * mass)
    y = norm(v if v @ G @ pilot >= 0 else -v)
    return norm(x+y), y


def checkpoint(X):
    G = np.corrcoef(X, rowvar=False)
    G = (G + G.T) / 2
    np.fill_diagonal(G, 1.)
    d = (G**6).sum(axis=1)**(-.5)
    v = np.linalg.svd((X-X.mean(0)) / X.std(0) * d, full_matrices=False)[2][0] * d
    pilot = (v if v.sum() >= 0 else -v) / np.sqrt(v @ G @ v)
    w = pilot.copy()
    for t in range(1, 401):
        w, y = step(G, pilot, w, .95 if t == 1 else .96)
        if t == 120:  # Study 25-D compared against the undamped output weights.
            e0 = np.sqrt(2 - 2*abs(y @ G @ pilot))
    return dict(G=G.tolist(), pilot=pilot.tolist(), center=w.tolist(), e0=float(e0))


def prepare(folder, output):
    files = sorted(folder.glob("*.jsonl"))
    if len(files) != 38:
        raise ValueError("expected 38 JudgeBench files")
    raw = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    cases = [dict(name="JudgeBench "+name, regime=regime, **checkpoint(X))
             for name, regime, X in panels(folder)]
    output.write_text(json.dumps(dict(revision=REV, sha256=raw, cases=cases), allow_nan=False)+"\n")
