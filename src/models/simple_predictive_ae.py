import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplePredictiveAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_dim = 256
        
        # Simple encoder
        self.encoder = nn.Sequential(
            nn.Linear(75, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Simple memory bank
        self.memory_bank = SimpleMemoryBank(
            num_memories=50,
            memory_dim=hidden_dim
        )
        
        # Simple decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 75),
        )
        
        # Future predictor
        self.future_predictor = nn.Linear(hidden_dim, 75)
        
    def forward(self, x):
        # Encode
        z = self.encoder(x)
        
        # Memory query
        z_hat, mem_similarity = self.memory_bank(z)
        
        # Reconstruct
        reconstruction = self.decoder(z_hat)
        
        # Future prediction (simple)
        future_prediction = self.future_predictor(z_hat[:, -1:, :])
        
        return reconstruction, future_prediction, mem_similarity

class SimpleMemoryBank(nn.Module):
    def __init__(self, num_memories, memory_dim, temperature=0.1):
        super().__init__()
        self.num_memories = num_memories
        self.memory_dim = memory_dim
        self.temperature = temperature
        self.memory = nn.Parameter(torch.randn(num_memories, memory_dim))
        
    def forward(self, z):
        batch_size, seq_len, hidden_dim = z.shape
        z_flat = z.reshape(-1, hidden_dim)
        
        similarity = F.linear(F.normalize(z_flat, dim=-1), 
                            F.normalize(self.memory, dim=-1)) / self.temperature
        mem_weights = F.softmax(similarity, dim=-1)
        z_hat_flat = torch.matmul(mem_weights, self.memory)
        z_hat = z_hat_flat.reshape(batch_size, seq_len, hidden_dim)
        
        return z_hat, torch.max(similarity, dim=-1)[0].reshape(batch_size, seq_len)