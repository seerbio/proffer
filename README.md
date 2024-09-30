<img alt="scry logo" src="./static/proffer-logo.png" height="128" align="left" style="margin: 8px">

**Proffer** is fast and flexible tool for *pro*tein in*fer*ence in bottom-up proteomics experiments.

## Installation  

This library requires Python 3.10+ and can be installed with pip:  

```shell
pip install proffer
```

## Basic Usage  

After installation, you can run the `proffer` CLI tool:

```shell
proffer data/percolator.txt --format tsv
```

By default output is written in JSON format to stdout.
Alternatively, the `-o` flag can be used to write results to Parquet:

```shell
proffer data/percolator.txt --output proffer-results.parquet
```

It is possible to configure the column names used, as well as the approach used to pick protein groups.
To learn more about the available options you can run:

```shell
proffer --help
```

## Python usage

To use Proffer in your Python code, call `proffer.infer` with a Polars DataFrame:

```python
import proffer

result_frame = proffer.infer(polars_frame)
```

It is possible to configure the column names used, as well as the approach used to pick protein groups.
To learn more about the available options you can run:

```python
help(proffer.infer)
```

## Usage with Scry

_Coming soon_