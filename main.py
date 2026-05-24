from train import train
from evaluate import evaluate

if __name__ == "__main__":
    print("=" * 45)
    print("   JEPA-QA : Dual-Process Question Answering")
    print("=" * 45)

    # Phase 1 : Entraînement
    losses = train(epochs=5, batch_size=32, lr=1e-3)

    # Phase 2 : Évaluation
    evaluate(max_samples=500)