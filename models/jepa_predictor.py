import torch
import torch.nn as nn

class JEPAPredictor(nn.Module):
    """
    Coeur du projet : prédit la représentation latente d'une bonne réponse
    à partir du contexte + question, sans jamais voir les tokens bruts.
    C'est la logique JEPA appliquée au texte.
    """
    def __init__(self, input_dim=768, hidden_dim=512, output_dim=384):
        super().__init__()
        # input_dim = 384 (contexte) + 384 (question) = 768
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, context_emb: torch.Tensor, question_emb: torch.Tensor) -> torch.Tensor:
        # Concatène contexte + question → prédit l'embedding de la réponse
        x = torch.cat([context_emb, question_emb], dim=-1)
        return self.predictor(x)  # shape: (batch, 384)