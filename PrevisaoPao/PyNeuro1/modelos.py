"""
Modelos Base - PyNeuro1
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import os

class ModeloBase(nn.Module):
    """Classe base para todos os modelos PyNeuro1."""
    
    def __init__(self, nome: str = "Modelo"):
        super().__init__()
        self.nome = nome
        self.historico_perda = []
        self.historico_val = []
    
    def contar_parametros(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def salvar(self, caminho: str):
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        torch.save(self.state_dict(), caminho)
        print(f"Modelo {self.nome} salvo em {caminho}")
    
    def carregar(self, caminho: str):
        if os.path.exists(caminho):
            self.load_state_dict(torch.load(caminho))
            print(f"Modelo carregado de {caminho}")
        else:
            print(f"Arquivo {caminho} não encontrado.")
