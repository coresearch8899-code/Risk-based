"""Imports figures lazily so result files exist before figures.py loads them."""


def main():
    import importlib, figures
    importlib.reload(figures)
    figures.main()
