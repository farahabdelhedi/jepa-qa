import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tqdm import tqdm
from models.encoder import TextEncoder
from models.jepa_predictor import JEPAPredictor

class QADataset(Dataset):
    def __init__(self, split="train", max_samples=2000):
        print(f"Chargement du dataset SQuAD ({split})...")
        raw = load_dataset("squad", split=split)
        # On garde max_samples exemples pour rester léger sur CPU
        self.data = raw.select(range(min(max_samples, len(raw))))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context  = item["context"][:300]   # tronqué pour CPU
        question = item["question"]
        answer   = item["answers"]["text"][0]
        return context, question, answer


def train(epochs=5, batch_size=32, lr=1e-3):
    encoder   = TextEncoder()
    predictor = JEPAPredictor()
    optimizer = optim.AdamW(predictor.parameters(), lr=lr)
    # Loss JEPA : on minimise la distance entre prédiction et vrai embedding réponse
    criterion = nn.CosineEmbeddingLoss()

    dataset    = QADataset(split="train", max_samples=2000)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"\nDébut de l'entraînement — {epochs} époques, {len(dataset)} exemples\n")
    losses = []

    for epoch in range(epochs):
        predictor.train()
        total_loss = 0

        for contexts, questions, answers in tqdm(dataloader, desc=f"Époque {epoch+1}/{epochs}"):
                    # Encodage + .clone() pour sortir du mode inference
                    with torch.no_grad():
                        ctx_emb = encoder.encode(list(contexts)).clone()
                        q_emb   = encoder.encode(list(questions)).clone()
                        ans_emb = encoder.encode(list(answers)).clone()

                    # Prédiction JEPA
                    pred_emb = predictor(ctx_emb, q_emb)

                    # Labels : 1 = la prédiction doit être proche de la vraie réponse
                    labels = torch.ones(pred_emb.size(0))
                    loss = criterion(pred_emb, ans_emb, labels)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"  → Loss moyenne : {avg_loss:.4f}")

    # Sauvegarde du modèle
    torch.save(predictor.state_dict(), "jepa_predictor.pth")
    print("\nModèle sauvegardé : jepa_predictor.pth")
    return losses