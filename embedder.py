"""Tiny bge-base-en-v1.5 embedder: int8 ONNX + tokenizers, no PyTorch. Uses ~150 MB of RAM."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_dir, max_len=256):
        d = Path(model_dir)
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False   # keep memory low on small servers
        so.enable_mem_pattern = False
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / "model_int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_len)

    def embed(self, texts, query=False, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            chunk = [(QUERY_PREFIX + t) if query else t for t in texts[i:i + batch]]
            self.tok.enable_padding()
            enc = self.tok.encode_batch(chunk)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            am = np.array([e.attention_mask for e in enc], dtype=np.int64)
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": am, "token_type_ids": np.zeros_like(ids)})[0]
            v = h[:, 0]  # bge uses the [CLS] vector
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.vstack(out).astype(np.float32)
