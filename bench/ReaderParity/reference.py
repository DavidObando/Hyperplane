"""Encode the ordered cases with the pinned SentenceTransformers reader."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

cases = json.loads(Path(__file__).with_name("cases.json").read_text())
texts = [text for c in cases for text in [c["question"], *c["options"], *c["states"]]]
model = SentenceTransformer(
    sys.argv[1], device="cpu",
    config_kwargs={"vision_config": None, "audio_config": None},
    model_kwargs={"dtype": torch.float32}, local_files_only=True,
)
values = model.encode(texts, prompt_name="Classification", batch_size=1,
                      normalize_embeddings=False, show_progress_bar=False)
values = np.asarray(values, dtype=np.float64)
values /= np.linalg.norm(values, axis=1, keepdims=True)
Path(sys.argv[2]).write_text(json.dumps(values.astype(np.float32).tolist()))
print(f"Encoded {len(texts)} texts; torch={torch.__version__}; device=cpu; dtype=float32")
