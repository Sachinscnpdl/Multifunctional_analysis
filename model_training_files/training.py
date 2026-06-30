"""Run the formula-screened training pipeline.

Use the explicit environment interpreter if shell activation is ambiguous:

    /home/sachin/anaconda3/envs/mlenv/bin/python training.py
"""

from scripts.training_formula_screened import main


if __name__ == "__main__":
    main()
