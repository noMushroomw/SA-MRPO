from setuptools import find_packages, setup

setup(
    name="samrpo",
    version="0.1.0",
    packages=find_packages(include=["samrpo", "samrpo.*"]),
    package_data={"samrpo": ["configs/*.yaml"]},
    python_requires=">=3.10",
)
