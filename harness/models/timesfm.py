"""
Google TimesFM 2.5 wrapper.
pip install transformers>=4.52  (TimesFM landed in HF transformers)
Checkpoint: "google/timesfm-2.0-500m-pytorch"

TimesFmModel supports output_hidden_states=True via the standard HF interface.
"""
import torch

from ..base import TSFMWrapper, EmbeddingOutput


class TimesFMWrapper(TSFMWrapper):
    """
    Wraps HuggingFace TimesFmModel for embedding extraction.

    hidden_states: tuple length num_layers+1. Each element is
    (batch, n_patches, hidden_size). Layer -1 = final decoder layer.

    TimesFM is a decoder-only model so hidden states are decoder layer outputs.
    """

    def _load_model(self):
        try:
            from transformers import TimesFmModel
        except ImportError:
            raise ImportError(
                "TimesFM requires transformers>=4.52: pip install -U transformers"
            )
        model = TimesFmModel.from_pretrained(
            self.checkpoint,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.eval().to(self.device)
        return model

    @property
    def num_layers(self):
        return self.model.config.num_hidden_layers

    def get_embeddings(
        self,
        x: torch.Tensor,
        layer_idx: int = -1,
        **kwargs,
    ) -> EmbeddingOutput:
        """
        x: (batch, seq_len) univariate  OR  (batch, seq_len, n_vars).
        TimesFM is channel-independent; multivariate is handled by
        flattening variables into the batch dimension.
        """
        x = x.to(self.device)

        if x.dim() == 3:
            B, T, V = x.shape
            x = x.permute(0, 2, 1).reshape(B * V, T)
            n_vars = V
        else:
            B = x.shape[0]
            n_vars = 1

        x = x.to(torch.bfloat16)

        # TimesFM expects a list of 1-D tensors
        inputs = [row for row in x]
        freq = [0] * len(inputs)  # 0 = high frequency (sub-daily)

        out = self.model(
            inputs=inputs,
            freq=freq,
            output_hidden_states=True,
        )

        hidden_states = out.hidden_states  # tuple of (B*V, n_patches, D)
        emb = hidden_states[layer_idx].float()  # (B*V, n_patches, D)

        if n_vars > 1:
            # reshape back: (B, V*n_patches, D)
            _, P, D = emb.shape
            emb = emb.reshape(B, n_vars * P, D)

        return EmbeddingOutput(
            embeddings=emb,
            pooled=self._mean_pool(emb),
            layer_idx=layer_idx,
            meta={"n_vars": n_vars},
        )
