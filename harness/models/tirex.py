"""
TiRex wrapper.
pip install tirex-ts
Checkpoint: "NX-AI/TiRex"

TiRex is xLSTM-based (not Transformer). We hook into the mLSTM / sLSTM
blocks to capture hidden state sequences.
"""
import torch
from typing import List

from ..base import TSFMWrapper, EmbeddingOutput


class TiRexWrapper(TSFMWrapper):
    """
    Wraps NX-AI TiRex (xLSTM) for embedding extraction.

    xLSTM blocks replace transformer layers; we register a hook on the
    target block to capture its output hidden-state sequence.
    """

    def _load_model(self):
        try:
            from tirex import load_model
        except ImportError:
            raise ImportError("pip install tirex-ts")
        model = load_model(self.checkpoint)
        if hasattr(model, "to"):
            model = model.to(self.device)
        model.eval()
        return model

    def _get_xlstm_blocks(self) -> List[torch.nn.Module]:
        m = self.model
        # TiRex stores the backbone as model.model or model.xlstm_stack.blocks
        for attr in (
            "model.xlstm_stack.blocks",
            "xlstm_stack.blocks",
            "backbone.blocks",
            "model.blocks",
            "blocks",
        ):
            obj = m
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__len__"):
                return list(obj)
        raise AttributeError(
            f"Cannot locate xLSTM blocks in {type(m)}. "
            "Inspect model.named_modules() and update _get_xlstm_blocks."
        )

    @property
    def num_layers(self) -> int:
        return len(self._get_xlstm_blocks())

    def get_embeddings(
        self,
        x: torch.Tensor,
        layer_idx: int = -1,
        **kwargs,
    ) -> EmbeddingOutput:
        """
        x: (batch, seq_len) univariate.
        """
        x = self._to_2d(x).float().to(self.device)

        blocks = self._get_xlstm_blocks()
        n = len(blocks)
        target = layer_idx if layer_idx >= 0 else n + layer_idx

        captured: List[torch.Tensor] = []

        def hook(module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h)

        handle = blocks[target].register_forward_hook(hook)
        try:
            self.model.forecast(x, prediction_length=1)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError("Forward hook did not capture any output.")

        emb = captured[0].float()  # (B, seq or patches, D)
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)  # ensure (B, T, D)

        return EmbeddingOutput(
            embeddings=emb,
            pooled=self._mean_pool(emb),
            layer_idx=layer_idx,
            meta={"actual_layer": target, "total_layers": n},
        )
