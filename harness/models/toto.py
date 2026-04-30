"""
TOTO (Datadog) wrapper.
pip install "toto-2 @ git+https://github.com/DataDog/toto.git#subdirectory=toto2"
Checkpoint: "Datadog/Toto-2.0-22m"  (or larger variants)

TOTO uses alternating temporal / variate attention blocks. We hook the
last attention block by default to get the hidden state sequence.
"""
import torch
from typing import List

from ..base import TSFMWrapper, EmbeddingOutput


class TotoWrapper(TSFMWrapper):
    """
    Wraps Datadog TOTO-2 for embedding extraction.

    Input: (batch, seq_len, n_vars) or (batch, seq_len) for univariate.
    TOTO natively handles multivariate via its variate-attention mechanism.
    """

    def _load_model(self):
        try:
            from toto2 import Toto2Model
        except ImportError:
            try:
                from toto.model.toto import Toto as Toto2Model  # fallback to v1
            except ImportError:
                raise ImportError(
                    "pip install 'toto-2 @ git+https://github.com/DataDog/toto.git"
                    "#subdirectory=toto2'"
                )
        model = Toto2Model.from_pretrained(self.checkpoint)
        model.eval().to(self.device)
        return model

    def _get_attention_blocks(self) -> List[torch.nn.Module]:
        m = self.model
        for attr in (
            "model.blocks",
            "transformer.blocks",
            "blocks",
            "model.layers",
            "layers",
        ):
            obj = m
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__len__"):
                return list(obj)
        raise AttributeError(
            f"Cannot locate attention blocks in {type(m)}. "
            "Inspect model.named_modules() and update _get_attention_blocks."
        )

    @property
    def num_layers(self) -> int:
        return len(self._get_attention_blocks())

    def _build_toto_input(self, x: torch.Tensor) -> dict:
        """
        x: (B, T, V)
        TOTO-2 expects: target (B, V, T), target_mask (B, V, T), series_ids (B, V)
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        B, T, V = x.shape
        target = x.permute(0, 2, 1).float()  # (B, V, T)
        target_mask = torch.ones(B, V, T, dtype=torch.bool, device=self.device)
        series_ids = torch.zeros(B, V, dtype=torch.long, device=self.device)
        return dict(target=target, target_mask=target_mask, series_ids=series_ids)

    def get_embeddings(
        self,
        x: torch.Tensor,
        layer_idx: int = -1,
        **kwargs,
    ) -> EmbeddingOutput:
        """
        x: (batch, seq_len) or (batch, seq_len, n_vars).
        """
        x = x.to(self.device)

        blocks = self._get_attention_blocks()
        n = len(blocks)
        target = layer_idx if layer_idx >= 0 else n + layer_idx

        captured: List[torch.Tensor] = []

        def hook(module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h)

        handle = blocks[target].register_forward_hook(hook)
        try:
            batch = self._build_toto_input(x)
            self.model(**batch)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError("Forward hook did not capture any output.")

        emb = captured[0].float()  # shape depends on TOTO internals: (B, V*T, D) or (B, T, D)
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)

        return EmbeddingOutput(
            embeddings=emb,
            pooled=self._mean_pool(emb),
            layer_idx=layer_idx,
            meta={"actual_layer": target, "total_layers": n},
        )
