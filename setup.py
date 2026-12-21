#!/usr/bin/env python
"""Optional install of the segmentron package (python setup.py develop). The scripts in tools/ do not need it:
they put the repository first on the Python path."""
from setuptools import find_packages, setup

setup(
    name="segmentron",
    version="0.1",
    description="TransCues, built on SegmenTron (https://github.com/LikeLy-Journey/SegmenTron).",
    packages=find_packages(include=("segmentron", "segmentron.*")),
)
