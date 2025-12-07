"""
Carregador de Dados Econômicos - Brasil
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple

@dataclass
class DadosEconomicos:
    datas: pd.DatetimeIndex
    preco_pao: np.ndarray
    preco_trigo: np.ndarray
    cotacao_dolar: np.ndarray
    ipca: np.ndarray

class CarregadorDadosBrasil:
    """
    Simula dados econômicos brasileiros realistas para treinamento.
    Baseado em tendências históricas (2010-2025).
    """
    
    def __init__(self, data_inicio: str = '2010-01-01', dias: int = 5000):
        self.datas = pd.date_range(start=data_inicio, periods=dias, freq='D')
        self.n = dias
        np.random.seed(42)
    
    def _simular_gbm(self, s0: float, mu: float, sigma: float) -> np.ndarray:
        """Simula Movimento Browniano Geométrico."""
        dt = 1/365
        retornos = np.random.normal(mu * dt, sigma * np.sqrt(dt), self.n)
        caminho = s0 * np.exp(np.cumsum(retornos))
        return caminho
    
    def _adicionar_sazonalidade(self, serie: np.ndarray, amplitude: float) -> np.ndarray:
        """Adiciona sazonalidade anual."""
        t = np.arange(self.n)
        sazonal = 1 + amplitude * np.sin(2 * np.pi * t / 365)
        return serie * sazonal
    
    def _adicionar_choques(self, serie: np.ndarray, prob: float, impacto: float) -> np.ndarray:
        """Adiciona choques repentinos (ex: guerra, crise)."""
        choques = np.random.choice([1.0, 1.0 + impacto], size=self.n, p=[1-prob, prob])
        return serie * np.cumprod(choques)
    
    def carregar_dados(self) -> DadosEconomicos:
        # 1. Dólar (R$ 1.70 em 2010 -> R$ 6.00+ em 2025)
        dolar = self._simular_gbm(s0=1.75, mu=0.08, sigma=0.15)
        dolar = self._adicionar_choques(dolar, prob=0.0005, impacto=0.10) # Crises cambiais
        
        # 2. Trigo (Commodity em USD)
        trigo_usd = self._simular_gbm(s0=200, mu=0.05, sigma=0.20)
        trigo_usd = self._adicionar_sazonalidade(trigo_usd, 0.05) # Safra
        trigo_brl = trigo_usd * dolar / 100 # Conversão aproximada
        
        # 3. IPCA (Inflação acumulada)
        # 3. IPCA (Inflação acumulada)
        # Converter taxa mensal (~0.5%) para diária: (1+tm)^(1/30) - 1
        mu_mensal = 0.005
        sigma_mensal = 0.002
        
        # Aproximação para diário
        mu_diario = (1 + mu_mensal)**(1/30) - 1
        sigma_diario = sigma_mensal / np.sqrt(30)
        
        ipca_diario = np.random.normal(mu_diario, sigma_diario, self.n)
        ipca_acumulado = np.cumprod(1 + ipca_diario)
        
        # 4. Preço do Pão Francês (kg)
        # Baseado em custos (Trigo + Energia/IPCA) + Margem
        # 2010: ~R$ 6.00 -> 2025: ~R$ 22.00
        custo_base = (trigo_brl * 0.4) + (ipca_acumulado * 5.0)
        margem = np.random.normal(1.2, 0.05, self.n)
        preco_pao = custo_base * margem
        
        # Suavização para realismo (preços não mudam todo dia drasticamente)
        preco_pao = pd.Series(preco_pao).rolling(window=7).mean().bfill().values
        
        return DadosEconomicos(
            datas=self.datas,
            preco_pao=preco_pao,
            preco_trigo=trigo_brl,
            cotacao_dolar=dolar,
            ipca=ipca_acumulado
        )
