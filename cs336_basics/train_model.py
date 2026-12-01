import torch
from torch import nn
from .nn import run_rmsnorm
from .nn import run_swiglu
from .model import run_multihead_self_attention_with_rope


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(d_model)
        )

        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_rmsnorm(
            d_model=x.shape[-1],
            eps=self.eps,
            weights=self.weight,
            in_features=x,
        )

class MultiHeadSelfAttentionWithRoPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.theta = theta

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

        with torch.no_grad():
            self.q_proj_weight.copy_(
                torch.randn(d_model, d_model) * 0.02
            )

            self.k_proj_weight.copy_(
                torch.randn(d_model, d_model) * 0.02
            )

            self.v_proj_weight.copy_(
                torch.randn(d_model, d_model) * 0.02
            )

            self.o_proj_weight.copy_(
                torch.randn(d_model, d_model) * 0.02
            )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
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
        
        with torch.no_grad():
            self.w1_weight.copy_(
                torch.randn(d_ff, d_model) * 0.02
            )

            self.w2_weight.copy_(
                torch.randn(d_model, d_ff) * 0.02
            )

            self.w3_weight.copy_(
                torch.randn(d_ff, d_model) * 0.02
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

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
    ):
        super().__init__()

        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttentionWithRoPE(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
        )

        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(
            d_model=d_model,
            d_ff=d_ff,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        # 第一处 Pre-Norm 和残差连接
        x = x + self.attn(
            self.ln1(x),
            token_positions=token_positions,
        )

        # 第二处 Pre-Norm 和残差连接
        x = x + self.ffn(
            self.ln2(x),
        )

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
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta

        self.token_embeddings_weight = nn.Parameter(
            torch.empty(vocab_size, d_model)
        )

        with torch.no_grad():
            self.token_embeddings_weight.copy_(
                torch.randn(vocab_size, d_model) * 0.02
            )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_final = RMSNorm(d_model)

        self.lm_head_weight = nn.Parameter(
            torch.empty(vocab_size, d_model)
        )

        with torch.no_grad():
            self.lm_head_weight.copy_(
                torch.randn(vocab_size, d_model) * 0.02
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape
        assert sequence_length <= self.context_length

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
                token_positions=token_positions,
            )

        x = self.ln_final(x)

        logits = torch.matmul(
            x,
            self.lm_head_weight.T,
        )

        return logits