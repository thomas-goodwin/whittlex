from pathlib import Path

from setuptools import find_packages, setup


setup(
    name="whittlex",
    version="1.0",
    description="Bayesian dynamic linear regression with ARMA, ARFIMA, and ARTFIMA errors",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy", "scipy", "pandas", "autograd", "torch", "numdifftools",
        "statsmodels", "matplotlib", "seaborn", "neuralforecast",
    ],
    extras_require={
        "test": ["pytest"],
        "notebook": ["jupyterlab"],
    },
)
