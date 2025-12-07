"""
Sistema de Previsão de Preço do Pão Francês com PyNeuro1
Autor: Luiz Tiago Wilcke
Data: 2025-12-07
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import os

from PyNeuro1.otimizadores import OtimizadorHibrido
from dados.carregador import CarregadorDadosBrasil
from dados.processador import ProcessadorSequencia
from modelos.preditor_pao import PreditorPao
from visualizacao.graficos import VisualizadorPao

# Configurações
JANELA = 60
HORIZONTE = 7
EPOCAS = 50
BATCH_SIZE = 32
LR = 0.001

def treinar_modelo():
    print("="*60)
    print("INICIANDO SISTEMA PREVISÃO PÃO - PyNeuro1")
    print("="*60)
    
    # 1. Carregar Dados
    print("\n[1/5] Gerando dados econômicos realistas (Brasil)...")
    carregador = CarregadorDadosBrasil(dias=3000) # ~8 anos
    dados = carregador.carregar_dados()
    
    # Criar DataFrame para visualização
    df = pd.DataFrame({
        'Pao': dados.preco_pao,
        'Trigo': dados.preco_trigo,
        'Dolar': dados.cotacao_dolar,
        'IPCA': dados.ipca
    }, index=dados.datas)
    
    # 2. Processar Sequências
    print("[2/5] Processando sequências temporais para tensores...")
    proc = ProcessadorSequencia(janela_historica=JANELA, horizonte_previsao=HORIZONTE)
    X, y = proc.preparar_dados(dados)
    
    # Divisão Treino/Teste (80/20)
    split = int(len(X) * 0.8)
    X_treino, X_teste = X[:split], X[split:]
    y_treino, y_teste = y[:split], y[split:]
    
    loader_treino = DataLoader(TensorDataset(X_treino, y_treino), batch_size=BATCH_SIZE, shuffle=True)
    
    # 3. Inicializar Modelo PyNeuro1
    print(f"[3/5] Inicializando arquitetura híbrida (LSTM + Atenção)...")
    modelo = PreditorPao(n_features=4, dim_oculta=64)
    otimizador = OtimizadorHibrido(modelo.parameters(), lr=LR)
    criterio = nn.MSELoss()
    
    # 4. Loop de Treinamento
    print(f"[4/5] Treinando por {EPOCAS} épocas...")
    hist_loss = []
    hist_val = []
    
    for epoca in range(EPOCAS):
        modelo.train()
        epoch_loss = 0
        
        for batch_X, batch_y in loader_treino:
            otimizador.zerar_grad()
            pred = modelo(batch_X)
            loss = criterio(pred, batch_y)
            loss.backward()
            otimizador.passo()
            epoch_loss += loss.item()
        
        # Validação
        modelo.eval()
        with torch.no_grad():
            pred_val = modelo(X_teste)
            loss_val = criterio(pred_val, y_teste)
            
        avg_loss = epoch_loss / len(loader_treino)
        hist_loss.append(avg_loss)
        hist_val.append(loss_val.item())
        
        otimizador.atualizar_lr(loss_val.item())
        
        if (epoca+1) % 10 == 0:
            print(f"  Época {epoca+1}/{EPOCAS} | Perda Treino: {avg_loss:.6f} | Val: {loss_val.item():.6f}")
            
    # 5. Avaliação e Visualização
    print("\n[5/5] Gerando previsões e gráficos...")
    vis = VisualizadorPao()
    
    # Previsão final no conjunto de teste
    modelo.eval()
    with torch.no_grad():
        pred_norm = modelo(X_teste).numpy()
    
    # Inverter normalização
    pred_real = proc.inverter_transformacao_y(pred_norm)
    y_teste_real = proc.inverter_transformacao_y(y_teste.numpy())
    
    # Ajustar datas para plotagem (últimos dados de teste)
    datas_teste = dados.datas[split + JANELA + HORIZONTE - 1 : split + JANELA + HORIZONTE - 1 + len(y_teste_real)]
    
    # Gráficos
    vis.plotar_treinamento(hist_loss, hist_val)
    vis.plotar_previsao(datas_teste, y_teste_real, pred_real)
    vis.plotar_correlacoes(df)
    
    print("\n" + "="*60)
    print(f"CONCLUÍDO! Gráficos salvos em 'saida_graficos/'")
    print(f"Preço Final Previsto: R$ {pred_real[-1]:.2f}/kg")
    print("="*60)

if __name__ == "__main__":
    treinar_modelo()
