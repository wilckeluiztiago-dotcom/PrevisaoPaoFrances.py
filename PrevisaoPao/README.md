# Previsão de Preço do Pão Francês com PyNeuro1 🥖🧠

**Autor:** Luiz Tiago Wilcke  
**Versão:** 1.0.0

---

## 📋 Sobre o Projeto

Este projeto implementa um sistema avançado de Inteligência Artificial para prever o preço do pão francês no Brasil. O diferencial é o uso da **PyNeuro1**, uma biblioteca customizada de Deep Learning construída sobre o PyTorch, projetada especificamente para séries temporais financeiras.

O modelo utiliza uma arquitetura híbrida combinando **LSTM (Long Short-Term Memory)**, **Mecanismos de Atenção Temporal** e **Blocos Residuais** para capturar padrões complexos em dados macroeconômicos.

## 🚀 Tecnologias

- **PyNeuro1:** Biblioteca proprietária de redes neurais (Core, Camadas, Otimizadores).
- **PyTorch:** Backend de computação tensorial.
- **Pandas/NumPy:** Manipulação de dados.
- **Seaborn/Matplotlib:** Visualização de dados.

## 📊 Dados Utilizados (Simulação Realista)

O sistema treina com base em variáveis históricas correlacionadas:
1.  **Preço do Trigo (Commodity):** Principal matéria-prima.
2.  **Cotação do Dólar (USD/BRL):** Impacta custos de importação.
3.  **IPCA (Inflação):** Custo geral de energia e serviços.
4.  **Histórico do Pão:** Série temporal do próprio preço.

## 🧠 Arquitetura da Rede (PyNeuro1)

```python
PreditorPao(
  (lstm): CamadaLSTM(input=4, hidden=64, layers=2)
  (atencao): CamadaAtencaoTemporal(focus=temporal_shocks)
  (res_block): CamadaResidual(deep_features)
  (saida): CamadaDensa(linear_projection)
)
```

## 🛠️ Como Executar

1.  Instale as dependências:
    ```bash
    pip install torch numpy pandas matplotlib seaborn scikit-learn
    ```

2.  Execute o treinamento:
    ```bash
    python3 main.py
    ```

3.  Verifique os resultados na pasta `saida_graficos/`.

## 📈 Resultados Gerados

O sistema gera automaticamente:
- `perda_treinamento.png`: Curva de convergência do modelo.
- `previsao_final.png`: Comparativo entre preço real e previsto.
- `correlacao_heatmap.png`: Mapa de calor das variáveis econômicas.

---
*Desenvolvido por Luiz Tiago Wilcke para demonstração de capacidades avançadas em IA.*
