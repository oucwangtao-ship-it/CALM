# Adaptation methods:
#   CALM   = main method
#   Source = zero-adaptation baseline
#   Tent   = entropy-minimisation baseline
from methods.calm import CALM
from methods.source import Source
from methods.tent import Tent

__all__ = ['CALM', 'Source', 'Tent']
