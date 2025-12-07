"""
PyNeuro1: Biblioteca Avançada de Redes Neurais
Autor: Luiz Tiago Wilcke
Versão: 1.0.0

Uma extensão poderosa sobre o PyTorch com recursos avançados para séries temporais.
"""

from .core import Tensor, AutoGrad
from .camadas import CamadaDensa, CamadaLSTM, CamadaAtencaoTemporal
from .otimizadores import OtimizadorHibrido
from .modelos import ModeloBase
