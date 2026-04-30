"""
MOIRAI-2 wrapper.
pip install uni2ts
Checkpoint: "Salesforce/moirai-2.0-R-small"  (or -base / -large)

MOIRAI-2 is a decoder-only Transformer from Salesforce. Hidden states are
not directly exposed, so we use a forward hook on the transformer layers.
"""
import torch
from typing import List

from ..base import TSFMWrapper, EmbeddingOutput


class MoiraiWrapper(TSFMWrapper):
    """
    Wraps Salesforce MOIRAI-2 (uni2ts) for embedding extraction.

    The model is loaded as a MoiraiModule. The transformer layers are
    accessed via model.transformer.layers (or model.module.layers).
    Hook is registered on the target decoder layer to capture the
    hidden state before the output projection.
    """

    def __init__(self, checkpoint: str, device: str = "cpu", patch_size: int = 32, **kwargs):
        super().__init__(checkpoint, device, **kwargs)
        self.patch_size = patch_size

    def _load_model(self):
        try:
            from uni2ts.model.moirai import MoiraiModule
        except ImportError:
            raise ImportError(
                "Install uni2ts: pip install uni2ts  or  "
                "pip install git+https://github.com/SalesforceAIResearch/uni2ts.git"
            )
        model = MoiraiModule.from_pretrained(self.checkpoint)
        model.eval().to(self.device)
        return model

    @property
    def num_layers(self) -> int:
        cfg = self.model.config
        return getattr(cfg, "num_layers", getattr(cfg, "n_layers", None))

    def _get_transformer_layers(self) -> List[torch.nn.Module]:
        m = self.model
        for attr in (
            "module.transformer.layers",
            "transformer.layers",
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
            f"Cannot locate transformer layers in {type(m)}. "
            "Inspect model.named_modules() and update _get_transformer_layers."
        )

    def _build_moirai_input(self, x: torch.Tensor):
        """
        Convert raw tensor to the dict format expected by MoiraiModule.
        x: (B, T) float32
        """
        import numpy as np
        from einops import rearrange

        B, T = x.shape
        # MOIRAI expects: target, observed_mask, time_id, variate_id, prediction_mask, patch_size
        target = x.unsqueeze(1)   # (B, 1, T) — single variate
        observed = torch.ones_like(target, dtype=torch.bool)
        patch_size = torch.full((B,), self.patch_size, dtype=torch.long, device=self.device)

        return dict(
            target=target,
            observed_mask=observed,
            sample_id=torch.zeros(B, 1, dtype=torch.long, device=self.device),
            time_id=torch.arange(T, device=self.device).unsqueeze(0).unsqueeze(0).expand(B, 1, -1),
            variate_id=torch.zeros(B, 1, T, dtype=torch.long, device=self.device),
            prediction_mask=torch.zeros(B, 1, T, dtype=torch.bool, device=self.device),
            patch_size=patch_size,
        )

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

        layers = self._get_transformer_layers()
        n = len(layers)
        target = layer_idx if layer_idx >= 0 else n + layer_idx

        captured: List[torch.Tensor] = []

        def hook(module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h)

        handle = layers[target].register_forward_hook(hook)
        try:
            batch = self._build_moirai_input(x)
            self.model(**batch)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError("Forward hook did not capture any output.")

        emb = captured[0].float()  # (B, n_patches, D)

        return EmbeddingOutput(
            embeddings=emb,
            pooled=self._mean_pool(emb),
            layer_idx=layer_idx,
            meta={"actual_layer": target, "total_layers": n},
        )
