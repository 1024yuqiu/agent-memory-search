"""Run multilingual E5 locally with masked mean pooling and L2 normalization."""

import os
from functools import cached_property
from hashlib import file_digest, sha256

import numpy as np

from .sources import local_path


class E5:
    def __init__(self, directory, threads=2):
        directory = local_path(directory)
        self.model = directory / "model_quantized.onnx"
        if not self.model.is_file():
            self.model = directory / "onnx" / "model_quantized.onnx"
        self.tokenizer = directory / "tokenizer.json"
        self.threads = threads
        for path in (self.model, self.tokenizer):
            if not path.is_file():
                raise ValueError(f"Missing {path.name} in model directory. See the README for manual setup.")

    @cached_property
    def identity(self):
        digest = sha256(b"multilingual-e5-small:masked-mean:l2:512:v1")
        for path in (self.model, self.tokenizer):
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
        return digest.hexdigest()

    @cached_property
    def runtime(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            session = ort.InferenceSession(str(self.model), options, providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(self.tokenizer))
            pad = tokenizer.token_to_id("<pad>")
            if pad is None or "last_hidden_state" not in {out.name for out in session.get_outputs()}:
                raise ValueError("Unexpected tokenizer or model output")
            tokenizer.enable_truncation(max_length=512)
            tokenizer.enable_padding(pad_id=pad, pad_token="<pad>")
        except Exception as exc:
            raise ValueError("Could not load multilingual E5. Check both local model files.") from exc
        return session, tokenizer

    def encode(self, texts, *, query=False):
        session, tokenizer = self.runtime
        prefix = "query: " if query else "passage: "
        encodings = tokenizer.encode_batch([prefix + text for text in texts])
        mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        feed = {item.name: inputs[item.name] for item in session.get_inputs()}
        hidden, = session.run(["last_hidden_state"], feed)
        sums = np.einsum("btd,bt->bd", hidden, mask.astype(np.float32))
        pooled = sums / mask.sum(axis=1, keepdims=True, dtype=np.float32)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-12)).astype(np.float32)
