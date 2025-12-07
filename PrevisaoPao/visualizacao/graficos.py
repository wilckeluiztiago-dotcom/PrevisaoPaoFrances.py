"""
Visualização de Resultados - Previsão Pão
Autor: Luiz Tiago Wilcke
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

class VisualizadorPao:
    """Gera gráficos avançados para o projeto."""
    
    def __init__(self, diretorio_saida: str = 'saida_graficos'):
        self.dir = diretorio_saida
        os.makedirs(self.dir, exist_ok=True)
        sns.set_theme(style="darkgrid")
    
    def plotar_treinamento(self, hist_perda: list, hist_val: list):
        plt.figure(figsize=(10, 6))
        plt.plot(hist_perda, label='Treino', color='blue')
        plt.plot(hist_val, label='Validação', color='orange', linestyle='--')
        plt.title('Convergência do Modelo PyNeuro1', fontsize=14)
        plt.xlabel('Épocas')
        plt.ylabel('Perda (MSE)')
        plt.legend()
        plt.savefig(f"{self.dir}/perda_treinamento.png")
        plt.close()
    
    def plotar_previsao(self, datas, real, previsto, titulo: str = "Previsão Preço Pão Francês"):
        plt.figure(figsize=(14, 8))
        
        # Plotar dados reais
        plt.plot(datas, real, label='Preço Real (Histórico)', color='gray', alpha=0.6)
        
        # Plotar previsão (últimos N dias)
        n_prev = len(previsto)
        plt.plot(datas[-n_prev:], previsto, label='Previsão PyNeuro1', color='red', linewidth=2)
        
        # Destaque para a área de previsão
        plt.axvline(x=datas[-n_prev], color='green', linestyle='--', label='Início Previsão')
        
        plt.title(titulo, fontsize=16, fontweight='bold')
        plt.xlabel('Data')
        plt.ylabel('Preço (R$/kg)')
        plt.legend()
        plt.savefig(f"{self.dir}/previsao_final.png")
        plt.close()
    
    def plotar_correlacoes(self, df_dados):
        plt.figure(figsize=(10, 8))
        corr = df_dados.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlação: Pão vs Indicadores Econômicos')
        plt.savefig(f"{self.dir}/correlacao_heatmap.png")
        plt.close()
