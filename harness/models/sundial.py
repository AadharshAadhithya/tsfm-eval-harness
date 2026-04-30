"""
Sundial (Timer 3.0) wrapper.
Checkpoint: "thuml/sundial-base-128m"
Loaded via AutoModelForCausalLM with trust_remote_code=True.

Sundial is a decoder-only model with no output_hidden_states kwarg.
We extract embeddings via a forward hook registered on each decoder layer.
"""
import torch
from typing import List

from ..base import TSFMWrapper, EmbeddingOutput


class SundialWrapper(TSFMWrapper):
    """
    Wraps the Sundial (Timer 3.0) decoder-only model.

    Uses a forward hook on transformer decoder layers to capture hidden states
    at the requested layer. The model tokenises the raw time series into
    patches internally.
    """

    def _load_model(self):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            raise ImportError("pip install transformers")

        model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        model.eval().to(self.device)
        return model

    @property
    def num_layers(self) -> int:
        cfg = self.model.config
        # Timer/Sundial config uses n_layer or num_hidden_layers
        return getattr(cfg, "n_layer", getattr(cfg, "num_hidden_layers", None))

    def _get_decoder_layers(self) -> List[torch.nn.Module]:
        """Return the list of transformer decoder layer modules."""
        m = self.model
        # Common attribute names across Timer / Sundial variants
        for attr in ("layers", "transformer.h", "model.layers", "decoder.layers"):
            obj = m
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__len__"):
                return list(obj)
        raise AttributeError(
            f"Cannot locate decoder layers in {type(m)}. "
            "Inspect model.named_modules() and update _get_decoder_layers."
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

        layers = self._get_decoder_layers()
        n = len(layers)
        target = layer_idx if layer_idx >= 0 else n + layer_idx

        captured: List[torch.Tensor] = []

        def hook(module, _inp, output):
            # output may be a tuple (hidden, ...) or a plain tensor
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h)

        handle = layers[target].register_forward_hook(hook)
        try:
            # Sundial / Timer generate-style inference: pass raw series
            self.model(x)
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
