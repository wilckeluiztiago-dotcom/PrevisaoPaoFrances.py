"""
Otimizadores Híbridos - PyNeuro1
Autor: Luiz Tiago Wilcke
"""

import torch.optim as optim
from typing import Iterator

class OtimizadorHibrido:
    """
    Wrapper para otimizadores do PyTorch com funcionalidades extras
    como Lookahead ou agendamento cíclico.
    """
    
    def __init__(self, parametros: Iterator, tipo: str = 'adamw', 
                 lr: float = 1e-3, weight_decay: float = 1e-4):
        self.tipo = tipo
        
        if tipo == 'adam':
            self.opt = optim.Adam(parametros, lr=lr, weight_decay=weight_decay)
        elif tipo == 'adamw':
            self.opt = optim.AdamW(parametros, lr=lr, weight_decay=weight_decay)
        elif tipo == 'sgd':
            self.opt = optim.SGD(parametros, lr=lr, momentum=0.9, weight_decay=weight_decay)
        elif tipo == 'rmsprop':
            self.opt = optim.RMSprop(parametros, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Otimizador {tipo} não suportado.")
            
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode='min', factor=0.5, patience=10
        )
    
    def zerar_grad(self):
        self.opt.zero_grad()
    
    def passo(self):
        self.opt.step()
    
    def atualizar_lr(self, perda_validacao: float):
        """Atualiza learning rate baseado na perda."""
        self.scheduler.step(perda_validacao)
    
    def obter_lr_atual(self) -> float:
        for param_group in self.opt.param_groups:
            return param_group['lr']
