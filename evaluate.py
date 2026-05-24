import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from models.encoder import TextEncoder
from models.jepa_predictor import JEPAPredictor
from models.logic_checker import LogicChecker
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate(max_samples=500):
    encoder = TextEncoder()
    predictor = JEPAPredictor()
    predictor.load_state_dict(torch.load("jepa_predictor.pth", map_location="cpu"))
    predictor.eval()
    checker = LogicChecker(threshold=0.5)

    print("Chargement du dataset de validation...")
    raw = load_dataset("squad", split="validation")
    data = raw.select(range(max_samples))

    scores_correct = []
    scores_wrong   = []
    coherent_count = 0

    print(f"\nÉvaluation sur {max_samples} exemples...\n")

    for item in tqdm(data):
        context  = item["context"][:300]
        question = item["question"]
        answer   = item["answers"]["text"][0]

        # Crée une mauvaise réponse (réponse d'un autre exemple)
        wrong_answer = "The capital of France is Berlin and not Paris at all."

        with torch.no_grad():
            ctx_emb   = encoder.encode([context])
            q_emb     = encoder.encode([question])
            ans_emb   = encoder.encode([answer])
            wrong_emb = encoder.encode([wrong_answer])

            pred_emb = predictor(ctx_emb, q_emb)

        score_correct = checker.coherence_score(pred_emb, ans_emb).item()
        score_wrong   = checker.coherence_score(pred_emb, wrong_emb).item()

        scores_correct.append(score_correct)
        scores_wrong.append(score_wrong)

        if checker.is_coherent(torch.tensor(score_correct)):
            coherent_count += 1

    accuracy = coherent_count / max_samples * 100
    avg_correct = sum(scores_correct) / len(scores_correct)
    avg_wrong   = sum(scores_wrong)   / len(scores_wrong)

    print(f"\n{'='*45}")
    print(f"  Cohérence moyenne (bonne réponse)  : {avg_correct:.3f}")
    print(f"  Cohérence moyenne (mauvaise rép.)  : {avg_wrong:.3f}")
    print(f"  Taux de cohérence (seuil 0.5)      : {accuracy:.1f}%")
    print(f"{'='*45}\n")

    # Visualisation
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    sns.histplot(scores_correct, color="steelblue", label="Bonne réponse", kde=True, bins=30)
    sns.histplot(scores_wrong,   color="tomato",    label="Mauvaise réponse", kde=True, bins=30)
    plt.axvline(0.5, color="black", linestyle="--", label="Seuil (0.5)")
    plt.xlabel("Score de cohérence (cosine)")
    plt.ylabel("Fréquence")
    plt.title("Distribution des scores JEPA-QA")
    plt.legend()

    plt.subplot(1, 2, 2)
    labels = ["Bonne réponse", "Mauvaise réponse"]
    means  = [avg_correct, avg_wrong]
    colors = ["steelblue", "tomato"]
    bars = plt.bar(labels, means, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                 f"{val:.3f}", ha="center", fontsize=12)
    plt.ylim(0, 1)
    plt.title("Cohérence moyenne par type de réponse")
    plt.ylabel("Score moyen")

    plt.tight_layout()
    plt.savefig("resultats_jepa_qa.png", dpi=150)
    plt.show()
    print("Graphique sauvegardé : resultats_jepa_qa.png")