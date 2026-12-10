from setuptools import find_packages, setup

setup(
    name="prism",
    version="0.1.0",
    description="PRISM: per-part phase map and gait metrics for quadrupedal locomotion",
    license="BSD-3-Clause",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["numpy", "torch"],
)
