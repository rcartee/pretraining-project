import torch.nn as nn
import torch.nn.functional as nn_func
import torch

class TransformerDescriptor:
    def __init__(self, depth: int, d_embed: int, d_hidden: int, attn_heads: int, vocab_size: int):
        self.depth = depth
        self.d_embed = d_embed
        self.d_hidden = d_hidden

        assert d_embed % attn_heads == 0
        self.attn_heads = attn_heads
        self.d_k = d_embed // attn_heads
        self.d_q = d_embed // attn_heads
        self.d_v = d_embed // attn_heads
        self.vocab_size = vocab_size

    def num_params(self) -> int:
        ffn_params: int = 3 * self.d_embed * self.d_hidden 
        kqv_params: int = self.d_embed * (self.d_k + self.d_q + self.d_v) * self.attn_heads
        w_o_params: int = self.d_embed * self.d_embed
        per_layer_params: int = ffn_params + kqv_params + w_o_params
        embed_dims: int = self.vocab_size * self.d_embed
        return per_layer_params * self.depth + embed_dims


class TransformerLayer(nn.Module):
    def __init__(self, descriptor: TransformerDescriptor):
        super().__init__()


        self.ffn_up = nn.Linear(descriptor.d_embed, 2*descriptor.d_hidden, dtype=torch.float32, bias=False)
        self.ffn_down = nn.Linear(descriptor.d_hidden, descriptor.d_embed, dtype=torch.float32, bias=False)

        self.ffn_norm = nn.RMSNorm(descriptor.d_embed, dtype=torch.float32)

        self.qkv = nn.Linear(descriptor.d_embed, (descriptor.d_q + descriptor.d_k + descriptor.d_v) * descriptor.attn_heads, dtype=torch.float32, bias=False) 

        self.o = nn.Linear(descriptor.d_embed, descriptor.d_embed, dtype=torch.float32, bias=False)

        self.attn_norm = nn.RMSNorm(descriptor.d_embed, dtype=torch.float32)

        self.descriptor = descriptor

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        batch, length, embed = input.shape
        input_norm: torch.Tensor = self.attn_norm(input)

        qkv: torch.Tensor = self.qkv(input_norm)
        q, k, v = torch.chunk(qkv, 3, -1)

        q = q.view(batch, length, self.descriptor.attn_heads, self.descriptor.d_q).transpose(1, 2)
        k = k.view(batch, length, self.descriptor.attn_heads, self.descriptor.d_k).transpose(1, 2) 
        v = v.view(batch, length, self.descriptor.attn_heads, self.descriptor.d_v).transpose(1, 2) 

        attn: torch.Tensor = nn.functional.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            is_causal=True
        )
        attn_out = self.o(attn.transpose(1, 2).reshape(batch, length, embed))


        post_attn: torch.Tensor = input + attn_out

        ffn_norm: torch.Tensor = self.ffn_norm(post_attn)

        
        up_proj: torch.Tensor = self.ffn_up(ffn_norm)
        gate, proj = torch.chunk(up_proj, 2, -1)
        gate = nn.functional.silu(gate)
        activations: torch.Tensor = torch.mul(gate, proj)
        down_proj: torch.Tensor = self.ffn_down(activations)
        return down_proj + post_attn  


class Transformer(nn.Module):
    def __init__(self, descriptor: TransformerDescriptor, vocab_size: int, context_length: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, descriptor.d_embed, dtype=torch.float32)
        self.unembedding = nn.Linear(descriptor.d_embed, vocab_size, dtype=torch.float32, bias=False)
        self.embedding.weight = self.unembedding.weight
    
        self.blocks = nn.ModuleList(
            TransformerLayer(descriptor) for _ in range(descriptor.depth)
        )
        self.position_emb = nn.Embedding(context_length, descriptor.d_embed, dtype=torch.float32)

        self.out_norm = nn.RMSNorm(descriptor.d_embed, dtype=torch.float32)
        

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        emb: torch.Tensor = self.embedding.forward(input) + self.position_emb(torch.arange(input.shape[1], device=input.device))
        for block in self.blocks:
            emb = block.forward(emb)
        emb = self.out_norm(emb)
        logits = self.unembedding.forward(emb)
        
        return logits