"""E5 query/document embedding helpers with explicit truncation guards."""
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_SEQUENCE_LENGTH = 512

class E5Encoder:
    def __init__(self, model_name=MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.tokenizer = self.model.tokenizer
        self.max_length = min(MAX_SEQUENCE_LENGTH, self.model.max_seq_length)

    def _validate(self, texts, prefix):
        prepared = [prefix + text.strip() for text in texts]
        for i, text in enumerate(prepared):
            count = len(self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
            if count > self.max_length:
                raise ValueError(f"Input {i} has {count} tokens; model limit is {self.max_length}. Re-chunk or shorten it.")
        return prepared

    def encode_passages(self, passages):
        texts = self._validate(passages, "passage: ")
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def encode_queries(self, queries):
        texts = self._validate(queries, "query: ")
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
