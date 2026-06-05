from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="amd-instinct-ml-toolkit",
    version="0.1.0",
    author="Bendi Asputra",
    author_email="bendidiasputra@users.noreply.github.com",
    description="A comprehensive toolkit for optimizing ML workloads on AMD Instinct GPUs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/bendidiasputra/amd-instinct-ml-toolkit",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "py-cpuinfo>=9.0",
        "psutil>=5.9",
        "tabulate>=0.9",
        "rich>=13.0",
    ],
    extras_require={
        "gpu": ["pyrsmi>=0.0.4"],
        "dev": ["pytest>=7.0", "pytest-cov>=4.0", "black>=23.0", "ruff>=0.1"],
        "serving": ["vllm>=0.3", "sglang>=0.1"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Hardware :: Hardware Drivers",
    ],
    keywords="amd rocm instinct mi300x gpu machine-learning pytorch llm",
    project_urls={
        "Bug Reports": "https://github.com/bendidiasputra/amd-instinct-ml-toolkit/issues",
        "Source": "https://github.com/bendidiasputra/amd-instinct-ml-toolkit",
    },
)
