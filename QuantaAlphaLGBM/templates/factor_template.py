import pandas as pd
import numpy as np
import os
import sys

# Add parent python dir to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python'))

from expr_parser import parse_expression, parse_symbol
from function_lib import *


def calculate_factor(expr: str, name: str):
    df = pd.read_pickle('./daily_pv.pkl')

    expr = parse_symbol(expr, df.columns)
    expr = parse_expression(expr)

    # replace '$var' by 'df['var'] to extract var's actual values
    for col in df.columns:
        expr = expr.replace(col[1:], f"df['{col}']")

    df[name] = eval(expr)
    result = df[name].astype(np.float64)

    if os.path.exists('result.pkl'):
        os.remove('result.pkl')
    result.to_pickle('result.pkl')
    print(f"Factor '{name}' computed successfully. Shape: {result.shape}")


if __name__ == '__main__':
    # Placeholders - Claude will replace these when creating factor.py
    expr = "EXPRESSION_PLACEHOLDER"
    name = "NAME_PLACEHOLDER"
    calculate_factor(expr, name)
