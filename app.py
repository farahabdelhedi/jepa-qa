from flask import Flask, render_template, request, jsonify
import torch
import re
from models.encoder import TextEncoder
from models.jepa_predictor import JEPAPredictor
from models.logic_checker import LogicChecker
from transformers import T5ForConditionalGeneration, T5Tokenizer

app = Flask(__name__)

# ── Chargement JEPA ──────────────────────────────────────────
print("Chargement du modèle JEPA-QA...")
encoder   = TextEncoder()
predictor = JEPAPredictor()
predictor.load_state_dict(torch.load("jepa_predictor.pth", map_location="cpu"))
predictor.eval()
checker   = LogicChecker(threshold=0.5)
print("✓ JEPA prêt")

# ── Chargement flan-t5 ───────────────────────────────────────
print("Chargement de flan-t5-small (reformulation)...")
T5_MODEL  = "google/flan-t5-small"
t5_tok    = T5Tokenizer.from_pretrained(T5_MODEL)
t5_model  = T5ForConditionalGeneration.from_pretrained(T5_MODEL)
t5_model.eval()
print("✓ flan-t5 prêt\n")


def extract_candidates(context: str, n: int = 8) -> list:
    sentences = re.split(r'(?<=[.!?])\s+', context.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    candidates = []
    for sent in sentences:
        candidates.append(sent)
        words = sent.split()
        if len(words) > 8:
            mid = len(words) // 2
            candidates.append(" ".join(words[:mid]))
            candidates.append(" ".join(words[mid:]))
    seen, unique = set(), []
    for c in candidates:
        if c not in seen and len(c) > 10:
            seen.add(c)
            unique.append(c)
    return unique[:n]


def reformulate(question: str, context: str, top_extracts: list) -> str:
    import re
    q = question.lower().strip()
    best_extract = top_extracts[0]

    # ── WHAT MAKES / HOW DOES / WHY → retourne l'extrait JEPA directement ──
    if any(w in q for w in ["what makes", "how does", "why does", "what is the difference",
                             "how is", "what distinguishes"]):
        return best_extract

    # ── WHO → cherche un nom propre ──
    if any(w in q for w in ["who", "which person", "which engineer", "which scientist"]):
        names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', context)
        stopwords = {"The","It","This","That","In","At","By","Of","An","A",
                     "Its","He","She","They","We","World","Fair","France","Paris"}
        names = [n for n in names if not any(w in n for w in stopwords)]
        if names:
            return names[0]

    # ── HOW MANY → cherche un nombre ──
    if any(w in q for w in ["how many", "how much", "how long", "how tall"]):
        for ext in top_extracts[:3]:
            nums = re.findall(
                r'\b(\d[\d,]*(?:\.\d+)?)\s*(times?|metres?|meters?|km|kg|years?|days?|chambers?|million|billion|%)?\b',
                ext
            )
            if nums:
                num, unit = nums[0]
                return f"{num} {unit}".strip()

    # ── WHEN → cherche une année ──
    if any(w in q for w in ["when", "what year", "what date"]):
        for ext in top_extracts[:3]:
            years = re.findall(r'\b(1[0-9]{3}|20[0-9]{2})\b', ext)
            if years:
                return years[0]

    # ── WHERE → cherche un lieu ──
    if any(w in q for w in ["where", "in which city", "in which country"]):
        places = re.findall(r'\bin\s+([A-Z][a-zA-Z\s]+?)(?:\.|,|\s+and|\s+it)', context)
        if places:
            return "In " + places[0].strip()

    # ── Fallback : flan-t5 ──
    prompt = (
        f"Context: {context[:400]}\n\n"
        f"Question: {question}\n\n"
        f"Relevant sentence: {best_extract[:200]}\n\n"
        f"Give a very short answer (1-5 words max):\nAnswer:"
    )
    inputs = t5_tok(prompt, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        outputs = t5_model.generate(
            **inputs, max_new_tokens=15, num_beams=6,
            length_penalty=0.3, early_stopping=True, no_repeat_ngram_size=2,
        )
    answer = t5_tok.decode(outputs[0], skip_special_tokens=True).strip()
    return answer if answer else best_extract
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data      = request.json
    context   = data.get("context", "").strip()
    question  = data.get("question", "").strip()
    mode      = data.get("mode", "auto")

    if not context or not question:
        return jsonify({"error": "Contexte et question requis"}), 400

    if mode == "auto":
        candidates = extract_candidates(context, n=8)
        if not candidates:
            return jsonify({"error": "Texte trop court"}), 400
    else:
        candidates = data.get("candidates", [])
        if len(candidates) < 2:
            return jsonify({"error": "Au moins 2 candidats requis"}), 400

    # ── JEPA : trouve le meilleur extrait ────────────────────
    with torch.no_grad():
        ctx_emb  = encoder.encode([context]).clone()
        q_emb    = encoder.encode([question]).clone()
        pred_emb = predictor(ctx_emb, q_emb)

        results = []
        for cand in candidates:
            cand_emb = encoder.encode([cand]).clone()
            score    = checker.coherence_score(pred_emb, cand_emb).item()
            results.append({
                "answer":   cand,
                "score":    round(score, 3),
                "coherent": bool(checker.is_coherent(torch.tensor(score)))
            })

    results.sort(key=lambda x: x["score"], reverse=True)

    # Passe les 3 meilleurs extraits à flan-t5
    top_extracts = [r["answer"] for r in results[:3]]
    final_answer = reformulate(question, context, top_extracts)

    return jsonify({
        "results":      results,
        "best":         results[0],
        "final_answer": final_answer,
    })


if __name__ == "__main__":
    app.run(debug=True)