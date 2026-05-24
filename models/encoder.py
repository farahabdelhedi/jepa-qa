from sentence_transformers import SentenceTransformer
import torch

class TextEncoder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dim = 384  # dimension des embeddings MiniLM

    def encode(self, texts: list[str]) -> torch.Tensor:
        embeddings = self.model.encode(texts, convert_to_tensor=True)
        return embeddings  # shape: (batch, 384)