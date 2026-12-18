from setuptools import setup, find_packages

setup(
    name="smaclite",
    version="0.0.1",
    description="SMAClite environment",
    author="Adam Michalski",
    url="https://github.com/micadam/smaclite",
    packages=find_packages(exclude=["contrib", "docs", "tests"]),
    classifiers=[
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    install_requires=["numpy", "gymnasium", "pygame", "scikit-learn", "Rtree>=1.1.0"],
    extras_require={"test": ["pytest"]},
    include_package_data=True,
)
