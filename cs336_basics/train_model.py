import torch
from torch import nn

from .model import (
    run_multihead_self_attention,
    run_multihead_self_attention_with_rope,
)
from .nn import (
    run_rmsnorm,
    run_silu,
    run_swiglu,
)


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(d_model)
        )

        self.eps = eps

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return run_rmsnorm(
            d_model=x.shape[-1],
            eps=self.eps,
            weights=self.weight,
            in_features=x,
        )


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        use_rope: bool,
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.use_rope = use_rope

        self.q_proj_weight = nn.Parameter(
            torch.empty(d_model, d_model)
        )
        self.k_proj_weight = nn.Parameter(
            torch.empty(d_model, d_model)
        )
        self.v_proj_weight = nn.Parameter(
            torch.empty(d_model, d_model)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(d_model, d_model)
        )

        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.q_proj_weight.copy_(
                torch.randn_like(
                    self.q_proj_weight
                ) * 0.02
            )
            self.k_proj_weight.copy_(
                torch.randn_like(
                    self.k_proj_weight
                ) * 0.02
            )
            self.v_proj_weight.copy_(
                torch.randn_like(
                    self.v_proj_weight
                ) * 0.02
            )
            self.o_proj_weight.copy_(
                torch.randn_like(
                    self.o_proj_weight
                ) * 0.02
            )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_rope:
            return run_multihead_self_attention_with_rope(
                d_model=self.d_model,
                num_heads=self.num_heads,
                max_seq_len=self.max_seq_len,
                theta=self.theta,
                q_proj_weight=self.q_proj_weight,
                k_proj_weight=self.k_proj_weight,
                v_proj_weight=self.v_proj_weight,
                o_proj_weight=self.o_proj_weight,
                in_features=x,
                token_positions=token_positions,
            )

        return run_multihead_self_attention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj_weight,
            k_proj_weight=self.k_proj_weight,
            v_proj_weight=self.v_proj_weight,
            o_proj_weight=self.o_proj_weight,
            in_features=x,
        )


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff

        self.w1_weight = nn.Parameter(
            torch.empty(d_ff, d_model)
        )
        self.w2_weight = nn.Parameter(
            torch.empty(d_model, d_ff)
        )
        self.w3_weight = nn.Parameter(
            torch.empty(d_ff, d_model)
        )

        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.w1_weight.copy_(
                torch.randn_like(
                    self.w1_weight
                ) * 0.02
            )
            self.w2_weight.copy_(
                torch.randn_like(
                    self.w2_weight
                ) * 0.02
            )
            self.w3_weight.copy_(
                torch.randn_like(
                    self.w3_weight
                ) * 0.02
            )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return run_swiglu(
            d_model=self.d_model,
            d_ff=self.d_ff,
            w1_weight=self.w1_weight,
            w2_weight=self.w2_weight,
            w3_weight=self.w3_weight,
            in_features=x,
        )


class SiLUFFN(nn.Module):
    """
    FFN(x) = W2(SiLU(W1(x)))

    w1: (d_ff, d_model)
    w2: (d_model, d_ff)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff

        self.w1_weight = nn.Parameter(
            torch.empty(d_ff, d_model)
        )
        self.w2_weight = nn.Parameter(
            torch.empty(d_model, d_ff)
        )

        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.w1_weight.copy_(
                torch.randn_like(
                    self.w1_weight
                ) * 0.02
            )
            self.w2_weight.copy_(
                torch.randn_like(
                    self.w2_weight
                ) * 0.02
            )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        hidden = torch.matmul(
            x,
            self.w1_weight.T,
        )

        hidden = run_silu(hidden)

        return torch.matmul(
            hidden,
            self.w2_weight.T,
        )


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        norm_type: str = "rmsnorm",
        norm_placement: str = "pre",
        pos_emb: str = "rope",
        ffn_type: str = "swiglu",
    ):
        super().__init__()

        valid_norm_types = {
            "rmsnorm",
            "none",
        }
        valid_norm_placements = {
            "pre",
            "post",
        }
        valid_pos_embs = {
            "rope",
            "nope",
        }
        valid_ffn_types = {
            "swiglu",
            "silu",
        }

        if norm_type not in valid_norm_types:
            raise ValueError(
                f"Invalid norm_type: {norm_type}"
            )

        if norm_placement not in valid_norm_placements:
            raise ValueError(
                f"Invalid norm_placement: {norm_placement}"
            )

        if pos_emb not in valid_pos_embs:
            raise ValueError(
                f"Invalid pos_emb: {pos_emb}"
            )

        if ffn_type not in valid_ffn_types:
            raise ValueError(
                f"Invalid ffn_type: {ffn_type}"
            )

        self.norm_type = norm_type
        self.norm_placement = norm_placement

        use_rope = pos_emb == "rope"

        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            use_rope=use_rope,
        )

        if ffn_type == "swiglu":
            self.ffn = SwiGLU(
                d_model=d_model,
                d_ff=d_ff,
            )
        else:
            self.ffn = SiLUFFN(
                d_model=d_model,
                d_ff=d_ff,
            )

        if norm_type == "rmsnorm":
            self.ln1 = RMSNorm(d_model)
            self.ln2 = RMSNorm(d_model)
        else:
            self.ln1 = None
            self.ln2 = None

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.norm_placement == "pre":
            if self.norm_type == "rmsnorm":
                attention_input = self.ln1(x)
            else:
                attention_input = x

            x = x + self.attn(
                attention_input,
                token_positions,
            )

            if self.norm_type == "rmsnorm":
                ffn_input = self.ln2(x)
            else:
                ffn_input = x

            x = x + self.ffn(ffn_input)

            return x

        attention_output = self.attn(
            x,
            token_positions,
        )

        x = x + attention_output

        if self.norm_type == "rmsnorm":
            x = self.ln1(x)

        ffn_output = self.ffn(x)

        x = x + ffn_output

        if self.norm_type == "rmsnorm":
            x = self.ln2(x)

        return x


class TrainableTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        norm_type: str = "rmsnorm",
        norm_placement: str = "pre",
        pos_emb: str = "rope",
        ffn_type: str = "swiglu",
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta

        self.norm_type = norm_type
        self.norm_placement = norm_placement
        self.pos_emb = pos_emb
        self.ffn_type = ffn_type

        self.token_embeddings_weight = nn.Parameter(
            torch.empty(vocab_size, d_model)
        )

        with torch.no_grad():
            self.token_embeddings_weight.copy_(
                torch.randn_like(
                    self.token_embeddings_weight
                ) * 0.02
            )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    norm_type=norm_type,
                    norm_placement=norm_placement,
                    pos_emb=pos_emb,
                    ffn_type=ffn_type,
                )
                for _ in range(num_layers)
            ]
        )

        if norm_type == "rmsnorm":
            self.ln_final = RMSNorm(d_model)
        else:
            self.ln_final = None

        self.lm_head_weight = nn.Parameter(
            torch.empty(vocab_size, d_model)
        )

        with torch.no_grad():
            self.lm_head_weight.copy_(
                torch.randn_like(
                    self.lm_head_weight
                ) * 0.02
            )

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.context_length:
            raise ValueError(
                "sequence length exceeds context length"
            )

        x = self.token_embeddings_weight[input_ids]

        token_positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(
            batch_size,
            sequence_length,
        )

        for layer in self.layers:
            x = layer(
                x,
                token_positions,
            )

        if self.ln_final is not None:
            x = self.ln_final(x)

        logits = torch.matmul(
            x,
            self.lm_head_weight.T,
        )

        return logits