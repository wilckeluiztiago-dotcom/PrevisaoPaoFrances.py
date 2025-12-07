"""
Camadas Avançadas - PyNeuro1
Autor: Luiz Tiago Wilcke

Implementações customizadas de camadas neurais.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class CamadaBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.treinavel = True

class CamadaDensa(CamadaBase):
    """Camada Densa (Fully Connected) com ativação customizável."""
    
    def __init__(self, entrada: int, saida: int, ativacao: str = 'mish'):
        super().__init__()
        self.linear = nn.Linear(entrada, saida)
        self.ativacao = ativacao
        self._inicializar_pesos()
    
    def _inicializar_pesos(self):
        nn.init.kaiming_normal_(self.linear.weight, mode='fan_out', nonlinearity='relu')
        if self.linear.bias is not None:
            nn.init.constant_(self.linear.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.ativacao == 'relu':
            return F.relu(out)
        elif self.ativacao == 'mish':
            return out * torch.tanh(F.softplus(out))  # Mish activation
        elif self.ativacao == 'swish':
            return out * torch.sigmoid(out)
        return out

class CamadaLSTM(CamadaBase):
    """Wrapper para LSTM com Dropout Variacional."""
    
    def __init__(self, entrada: int, oculta: int, camadas: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(entrada, oculta, num_layers=camadas, 
                           batch_first=True, dropout=dropout if camadas > 1 else 0)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h_n, c_n) = self.lstm(x)
        return self.dropout(out), (h_n, c_n)

class CamadaAtencaoTemporal(CamadaBase):
    """
    Mecanismo de Atenção Temporal (Global Attention Pooling).
    Calcula um peso para cada passo de tempo e agrega em um vetor de contexto.
    """
    
    def __init__(self, dim_oculta: int):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(dim_oculta, dim_oculta // 2),
            nn.Tanh(),
            nn.Linear(dim_oculta // 2, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, dim_oculta]
        
        # Calcular scores de atenção para cada time-step
        scores = self.score_net(x) # [batch, seq_len, 1]
        
        # Normalizar scores (pesos somam 1 ao longo do tempo)
        pesos = F.softmax(scores, dim=1) # [batch, seq_len, 1]
        
        # Média ponderada dos estados ocultos
        contexto = torch.sum(x * pesos, dim=1) # [batch, dim_oculta]
        
        return contexto, pesos

class CamadaResidual(CamadaBase):
    """Bloco Residual para redes profundas."""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.densa1 = CamadaDensa(dim, dim, ativacao='mish')
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.norm1(x)
        out = self.densa1(out.dados if hasattr(out, 'dados') else out)
        out = self.dropout(out)
        return self.norm2(out + res)
