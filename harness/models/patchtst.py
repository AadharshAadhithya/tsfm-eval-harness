"""
PatchTST wrapper.
HuggingFace model: PatchTSTModel (encoder-only) supports output_hidden_states.
Checkpoint example: "namctin/patchtst_etth1_pretrain"
"""
import torch
from transformers import PatchTSTModel, PatchTSTConfig

from ..base import TSFMWrapper, EmbeddingOutput


class PatchTSTWrapper(TSFMWrapper):
    """
    Wraps HuggingFace PatchTSTModel for embedding extraction.

    The model returns hidden_states as a tuple of length num_hidden_layers+1
    (patch embeddings + each transformer layer output). Layer -1 is the final
    transformer layer output.
    """

    def _load_model(self) -> PatchTSTModel:
        model = PatchTSTModel.from_pretrained(self.checkpoint)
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
        x: (batch, seq_len) univariate  OR  (batch, seq_len, n_vars) multivariate
        """
        x = x.to(self.device)

        # PatchTST expects (batch, seq_len, num_input_channels)
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (B, T, 1)

        out = self.model(
            past_values=x,
            output_hidden_states=True,
        )

        # hidden_states: tuple of (batch, n_vars, n_patches, d_model)
        # layer 0 = patch projection, layers 1..N = transformer layers
        hidden_states = out.hidden_states

        emb = hidden_states[layer_idx]  # (B, n_vars, n_patches, d_model)
        # Flatten n_vars × n_patches into token sequence
        B, V, P, D = emb.shape
        emb_seq = emb.reshape(B, V * P, D)  # (B, tokens, D)

        return EmbeddingOutput(
            embeddings=emb_seq,
            pooled=self._mean_pool(emb_seq),
            layer_idx=layer_idx,
            meta={"n_vars": V, "n_patches": P},
        )
