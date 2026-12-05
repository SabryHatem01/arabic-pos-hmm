import json, re
import numpy as np

TAG_AR = {
    "NOUN": "اسم", "VERB": "فعل", "ADJ": "صفة", "ADV": "ظرف",
    "ADP": "حرف جر", "PRON": "ضمير", "DET": "أداة تعريف",
    "CCONJ": "حرف عطف", "SCONJ": "أداة ربط", "NUM": "عدد",
    "PUNCT": "علامة ترقيم", "PART": "أداة", "AUX": "فعل مساعد",
    "PROPN": "اسم علم", "X": "أخرى/أجنبي", "SYM": "رمز", "INTJ": "تعجب",
}

def load_model(path="hmm_pos_model.json"):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {
        "tags": d["tags"],
        "log_pi": np.array(d["log_pi"]),
        "log_A": np.array(d["log_A"]),
        "unk": np.array(d["unk"]),
        "log_B": {w: np.array(v) for w, v in d["log_B"].items()},
    }

def tokenize(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)   # نشيل التشكيل والتطويل
    return re.findall(r"\w+|[^\w\s]", text)

def viterbi(words, model):
    log_pi, log_A = model["log_pi"], model["log_A"]
    log_B, unk, tags = model["log_B"], model["unk"], model["tags"]
    T, N = len(words), len(tags)
    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)
    delta[0] = log_pi + log_B.get(words[0], unk)
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + log_B.get(words[t], unk)
    path = [int(delta[-1].argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t][path[-1]]))
    path.reverse()
    return [tags[i] for i in path]

def tag_text(text, model):
    words = tokenize(text)
    if not words:
        return []
    pred = viterbi(words, model)
    return [(w, t, TAG_AR.get(t, ""), w in model["log_B"]) for w, t in zip(words, pred)]
