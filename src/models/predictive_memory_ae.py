import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.register_buffer('pe', None, persistent=False)
        
    def _make_pe(self, x):
        """Create positional encoding on the same device as x"""
        if self.pe is None or self.pe.size(0) < self.max_len:
            pe = torch.zeros(self.max_len, self.d_model, device=x.device)
            position = torch.arange(0, self.max_len, dtype=torch.float, device=x.device).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, self.d_model, 2, device=x.device).float() * 
                (-torch.log(torch.tensor(10000.0, device=x.device)) / self.d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0).transpose(0, 1)
            self.register_buffer('pe', pe, persistent=False)
        
        return self.pe

    def forward(self, x):
        pe = self._make_pe(x)
        return x + pe[:x.size(1), :].transpose(0, 1)

class MemoryBank(nn.Module):
    def __init__(self, num_memories, memory_dim, temperature=0.1):
        super().__init__()
        self.num_memories = num_memories
        self.memory_dim = memory_dim
        self.temperature = temperature
        self.memory = nn.Parameter(torch.Tensor(num_memories, memory_dim))
        nn.init.xavier_uniform_(self.memory)
        
    def forward(self, z):
        batch_size, seq_len, hidden_dim = z.shape
        z_flat = z.reshape(-1, hidden_dim)
        
        similarity = F.linear(F.normalize(z_flat, dim=-1), 
                            F.normalize(self.memory, dim=-1)) / self.temperature
        mem_weights = F.softmax(similarity, dim=-1)
        z_hat_flat = torch.matmul(mem_weights, self.memory)
        z_hat = z_hat_flat.reshape(batch_size, seq_len, hidden_dim)
        
        max_similarity = torch.max(F.softmax(similarity, dim=-1), dim=-1)[0]
        max_similarity = max_similarity.reshape(batch_size, seq_len)
        
        return z_hat, max_similarity

class PredictiveMemoryAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_dim = config['model']['hidden_dim']
        num_layers = config['model']['num_layers']
        num_heads = config['model']['num_heads']
        input_dim = config['model']['input_dim']  # Get from config
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=config['model']['dropout'],
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Input projection - UPDATED to use configurable input_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # Now uses input_dim from config
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(config['model']['dropout'])
        )
        
        # Memory Bank
        self.memory_bank = MemoryBank(
            num_memories=config['model']['num_memories'],
            memory_dim=hidden_dim
        )
        
        # Decoder
        self.decoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection - UPDATED to use configurable input_dim
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, input_dim)  # Now uses input_dim from config
        )
        
        # Future predictor - UPDATED to use configurable input_dim
        self.future_predictor = nn.Linear(hidden_dim, input_dim)  # Now uses input_dim
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        batch_size, seq_len, _ = x.shape
        
        # Project input with positional encoding
        x_proj = self.input_proj(x)
        x_proj = self.pos_encoder(x_proj)
        
        # Encode with transformer
        z = self.encoder(x_proj)
        
        # Memory query
        z_hat, mem_similarity = self.memory_bank(z)
        
        # Reconstruct current sequence
        recon_latent = self.decoder(z_hat)
        reconstruction = self.output_proj(recon_latent)
        
        # Simple future prediction
        future_prediction = self.future_predictor(z_hat[:, -1:, :])
        
        return reconstruction, future_prediction, mem_similarity