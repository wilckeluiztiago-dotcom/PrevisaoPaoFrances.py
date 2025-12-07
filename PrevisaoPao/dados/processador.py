"""
Processador de Dados para Redes Neurais
Autor: Luiz Tiago Wilcke
"""

import torch
import numpy as np
from typing import Tuple, List
from sklearn.preprocessing import MinMaxScaler

class ProcessadorSequencia:
    """Prepara dados temporais para treinamento de LSTM/Transformers."""
    
    def __init__(self, janela_historica: int = 30, horizonte_previsao: int = 7):
        self.janela = janela_historica
        self.horizonte = horizonte_previsao
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
    
    def preparar_dados(self, dados_eco) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Transforma dados brutos em tensores (amostras, janela, features).
        Features: [Preço Pão, Trigo, Dólar, IPCA]
        Target: Preço Pão futuro
        """
        # Montar matriz de features
        X_raw = np.column_stack([
            dados_eco.preco_pao,
            dados_eco.preco_trigo,
            dados_eco.cotacao_dolar,
            dados_eco.ipca
        ])
        
        y_raw = dados_eco.preco_pao.reshape(-1, 1)
        
        # Normalização
        X_norm = self.scaler_X.fit_transform(X_raw)
        y_norm = self.scaler_y.fit_transform(y_raw)
        
        X_seq, y_seq = [], []
        
        for i in range(len(X_norm) - self.janela - self.horizonte):
            # Janela de entrada: dias i até i+janela
            X_seq.append(X_norm[i : i + self.janela])
            
            # Alvo: preço no dia i+janela+horizonte
            y_seq.append(y_norm[i + self.janela + self.horizonte - 1])
            
        return (
            torch.FloatTensor(np.array(X_seq)),
            torch.FloatTensor(np.array(y_seq))
        )
    
    def inverter_transformacao_y(self, y_norm: np.ndarray) -> np.ndarray:
        return self.scaler_y.inverse_transform(y_norm.reshape(-1, 1)).flatten()
