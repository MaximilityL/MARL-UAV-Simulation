"""
Setup script for UAV simulation framework.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = requirements_file.read_text(encoding="utf-8").strip().split('\n')
    requirements = [req.strip() for req in requirements if req.strip() and not req.startswith('#')]

setup(
    name="uav-simulation-framework",
    version="2.1.1",
    author="UAV Simulation Framework Team",
    author_email="team@uav-sim.com",
    description="A modular framework for multi-agent UAV simulation and training",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/uav-simulation-framework",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Games/Entertainment :: Simulation",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.900",
        ],
        "viz": [
            "plotly>=5.0.0",
            "opencv-python>=4.5.0",
            "imageio>=2.19.0",
            "imageio-ffmpeg>=0.4.7",
        ],
        "logging": [
            "tensorboard>=2.8.0",
            "wandb>=0.12.0",
        ],
        "safe": [
            "safe-control-gym>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "uav-train=scripts.train:main",
            "uav-evaluate=scripts.evaluate:main",
            "uav-visualize=scripts.visualize:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md"],
    },
    zip_safe=False,
)
