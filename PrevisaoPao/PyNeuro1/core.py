"""
Núcleo da PyNeuro1
Autor: Luiz Tiago Wilcke

Wrappers avançados para tensores e autograd do PyTorch.
"""

import torch
import numpy as np
from typing import Union, List, Tuple

class Tensor:
    """Wrapper avançado para torch.Tensor com funcionalidades extras."""
    
    def __init__(self, dados: Union[np.ndarray, List, torch.Tensor], 
                 requer_grad: bool = False, dispositivo: str = 'cpu'):
        if isinstance(dados, torch.Tensor):
            self._t = dados
        else:
            self._t = torch.tensor(dados, dtype=torch.float32)
        
        if dispositivo == 'cuda' and torch.cuda.is_available():
            self._t = self._t.cuda()
        
        self._t.requires_grad = requer_grad
    
    @property
    def dados(self) -> torch.Tensor:
        return self._t
    
    @property
    def shape(self) -> torch.Size:
        return self._t.shape
    
    def para_numpy(self) -> np.ndarray:
        return self._t.detach().cpu().numpy()
    
    def __repr__(self):
        return f"PyNeuro1.Tensor({self._t})"
    
    # Operações básicas
    def __add__(self, outro):
        return Tensor(self._t + (outro._t if isinstance(outro, Tensor) else outro))
    
    def __mul__(self, outro):
        return Tensor(self._t * (outro._t if isinstance(outro, Tensor) else outro))
    
    def matmul(self, outro):
        return Tensor(torch.matmul(self._t, outro._t))
    
    def backward(self):
        self._t.backward()

class AutoGrad:
    """Gerenciador de contexto para gradientes."""
    
    @staticmethod
    def sem_grad():
        return torch.no_grad()
