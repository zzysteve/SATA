import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="sata",
    version="1.0.0",
    author="Zongye Zhang, Yuzhuo Cui",
    author_email="",
    description="SATA motion retargeting and generation demo",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src", include=["sata", "sata.*"]),
    python_requires=">=3.8",
)
