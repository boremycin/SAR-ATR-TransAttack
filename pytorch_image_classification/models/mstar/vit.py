from networkx import read_adjlist
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from ..initializer import create_initializer

def pair(t):
    return t if isinstance(t, tuple) else (t,t)

class FeedForwardLayer(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        return self.net(x)
        
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not(heads == 1 and dim_head == dim)
        
        self.heads = heads
        self.scale = dim_head ** (-0.5)
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout
        
        self.to_qkv = nn.Linear(dim, inner_dim*3, bias = True)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()
    
    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q,k,v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)
        
        # dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # attn = self.attend(dots)
        # attn = self.dropout(attn)
        
        # out = torch.matmul(attn, v)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p = self.dropout_p if self.training else 0.0
        )
        
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)
    
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head=dim_head, dropout=dropout),
                FeedForwardLayer(dim, mlp_dim, dropout=dropout)
            ]))
    
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)
    
class Network(nn.Module):
    def __init__(self, config, 
            dim = 384,
            heads = 6, 
            mlp_dim = 1536,
            patch_size = 16,
            pool = 'cls',
            channels = 3,
            dim_head = 64,
            dropout = 0.1,
            emb_dropout = 0.1         
        ):
        super().__init__()
        model_config = config.model.vit
        
        # parameters from .yaml file
        depth = model_config.depth
        image_size = config.dataset.image_size
        num_classes = config.dataset.n_classes
        
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        
        assert image_height % patch_height == 0 and image_width % patch_width == 0, "image dimensions must be divisible by the patch size"
        
        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        
        assert pool in {'cls', 'mean'}, 'pool type must be either cls or mean'
        num_cls_tokens = 1 if pool == 'cls' else 0
        
        self.to_patch_embedding = nn.Sequential(
            # Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size),
            nn.Flatten(2),
            # nn.LayerNorm(patch_dim),
            # nn.Linear(patch_dim, dim),
            # nn.LayerNorm(dim)
        )
        
        self.cls_token = nn.Parameter(torch.randn(1, num_cls_tokens, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + num_cls_tokens, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes) if num_classes > 0 else None
    
    def forward(self, x):
        batch = x.shape[0]
        x = self.to_patch_embedding(x).transpose(1,2)
        
        cls_tokens = repeat(self.cls_token,'1 n d -> b n d', b = batch)
        x = torch.cat((cls_tokens, x), dim = 1)
        
        seq = x.shape[1] # num of channels
        
        x = x + self.pos_embedding[:, :seq]
        x = self.dropout(x)
        x = self.transformer(x)
        
        if self.mlp_head is None:
            return x
        
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
        
        x = self.to_latent(x)
        return self.mlp_head(x)
        
        
        
        

