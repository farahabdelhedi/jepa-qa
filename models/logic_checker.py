import torch
import torch.nn.functional as F

class LogicChecker:
    """
    Module Dual-Process (inspiré du papier Speaking in Words, Thinking in Logic).
    Vérifie la cohérence entre la réponse prédite et la réponse candidate.
    Retourne un score de cohérence entre 0 et 1.
    """
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def coherence_score(
        self,
        predicted_emb: torch.Tensor,
        candidate_emb: torch.Tensor
    ) -> torch.Tensor:
        # Similarité cosinus entre la réponse prédite et la candidate
        score = F.cosine_similarity(predicted_emb, candidate_emb, dim=-1)
        return score  # valeur entre -1 et 1

    def is_coherent(self, score: torch.Tensor) -> torch.Tensor:
        return score >= self.threshold

    def rank_candidates(
        self,
        predicted_emb: torch.Tensor,
        candidates_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Classe plusieurs réponses candidates par cohérence avec la prédiction JEPA.
        candidates_emb: (num_candidates, 384)
        predicted_emb:  (1, 384)
        """
        scores = F.cosine_similarity(
            predicted_emb.unsqueeze(0) if predicted_emb.dim() == 1 else predicted_emb,
            candidates_emb,
            dim=-1
        )
        return scores.argsort(descending=True)