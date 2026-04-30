"""
Chronos-2 wrapper.
pip install chronos-forecasting>=2.0
Checkpoint example: "amazon/chronos-bolt-small"  (Chronos-2 family)

Multivariate support: variates within the same sample are passed as a
group to the Chronos-2 encoder via group_ids, letting the group-attention
layers mix information across them before pooling.
"""
import torch

from ..base import TSFMWrapper, EmbeddingOutput


class ChronosWrapper(TSFMWrapper):
    """
    Wraps the Chronos-2 pipeline for embedding extraction.

    Bypasses the high-level pipeline API to call the encoder directly so we
    can pass group_ids for multivariate inputs.  layer_idx is ignored
    (Chronos-2 is encoder-only; there is one set of hidden states).

    Input
    -----
    x : (B, T) univariate  OR  (B, T, V) multivariate.
        For multivariate the V variates of each sample share a group_id,
        enabling Chronos-2's group-attention to mix information across them.
    """

    def _load_model(self):
        try:
            from chronos import Chronos2Pipeline
        except ImportError:
            raise ImportError(
                "Install chronos-forecasting>=2.0: pip install chronos-forecasting"
            )
        return Chronos2Pipeline.from_pretrained(
            self.checkpoint,
            device_map=self.device,
            torch_dtype=torch.float32,
        )

    def _encode(self, x_flat: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        """
        x_flat   : (N, T) — all series stacked, already on model device.
        group_ids: (N,)   — series from the same sample share one id.
        Returns  : (N, n_patches, d_model) encoder hidden states.
        """
        inner = self.model.model   # Chronos2Pipeline.model → Chronos2Model
        patched, attn_mask, _ = inner._prepare_patched_context(
            x_flat, context_mask=None
        )
        input_embeds = inner.input_patch_embedding(patched)
        enc_out = inner.encoder(
            attention_mask=attn_mask,
            inputs_embeds=input_embeds,
            group_ids=group_ids,
            output_attentions=False,
        )
        return enc_out[0]  # (N, n_patches, d_model)

    def get_embeddings(
        self,
        x: torch.Tensor,
        layer_idx: int = -1,
        **kwargs,
    ) -> EmbeddingOutput:
        inner = self.model.model
        device = next(inner.parameters()).device

        if x.dim() == 2:
            # Univariate: (B, T) — each series is its own group
            B = x.shape[0]
            x_flat = x.float().to(device)
            group_ids = torch.arange(B, device=device)
            hidden = self._encode(x_flat, group_ids)   # (B, n_patches, D)
            return EmbeddingOutput(
                embeddings=hidden,
                pooled=self._mean_pool(hidden),
                layer_idx=layer_idx,
                meta={},
            )

        # Multivariate: (B, T, V)
        B, T, V = x.shape
        # Flatten so sample b's V variates are consecutive rows
        x_flat = x.permute(0, 2, 1).reshape(B * V, T).float().to(device)
        # Variates of the same sample share a group_id → [0,0, 1,1, ..., B-1,B-1]
        group_ids = torch.arange(B, device=device).repeat_interleave(V)

        hidden = self._encode(x_flat, group_ids)   # (B*V, n_patches, D)

        n_patches, D = hidden.shape[1], hidden.shape[2]
        # Mean-pool patches, then mean-pool variates → (B, D)
        pooled = hidden.mean(dim=1).reshape(B, V, D).mean(dim=1)
        # Keep patch sequence, averaged over variates → (B, n_patches, D)
        emb_seq = hidden.reshape(B, V, n_patches, D).mean(dim=1)

        return EmbeddingOutput(
            embeddings=emb_seq,
            pooled=pooled,
            layer_idx=layer_idx,
            meta={"n_vars": V},
        )
