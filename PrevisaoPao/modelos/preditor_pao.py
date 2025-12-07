"""
Preditor de Preço do Pão - Arquitetura Híbrida
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import sys
import os

# Adicionar diretório raiz ao path para importar PyNeuro1
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyNeuro1.modelos import ModeloBase
from PyNeuro1.camadas import CamadaLSTM, CamadaAtencaoTemporal, CamadaResidual, CamadaDensa

class PreditorPao(ModeloBase):
    """
    Rede Neural Híbrida (LSTM + Atenção + ResNet) para previsão de commodities.
    """
    
    def __init__(self, n_features: int, dim_oculta: int = 64, n_camadas_lstm: int = 2):
        super().__init__(nome="PreditorPao_v1")
        
        # 1. Processamento Temporal
        self.lstm = CamadaLSTM(n_features, dim_oculta, camadas=n_camadas_lstm, dropout=0.2)
        
        # 2. Mecanismo de Atenção (Foca em dias importantes da janela)
        self.atencao = CamadaAtencaoTemporal(dim_oculta)
        
        # 3. Processamento Profundo (ResNet)
        self.res_block1 = CamadaResidual(dim_oculta)
        self.res_block2 = CamadaResidual(dim_oculta)
        
        # 4. Saída
        self.saida = CamadaDensa(dim_oculta, 1, ativacao='linear')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, janela, features]
        
        # Extração de features temporais
        lstm_out, _ = self.lstm(x) # [batch, janela, dim_oculta]
        
        # Aplicar atenção temporal
        contexto, pesos_atencao = self.atencao(lstm_out) # [batch, dim_oculta]
        
        # Refinamento profundo
        features = self.res_block1(contexto)
        features = self.res_block2(features)
        
        # Previsão final
        predicao = self.saida(features)
        
        return predicao
