# Soil mechanics test analysis tool
Bundle of functions for plotting and analysing soil mechanics tests

## Install

General helpers (data handling, confidence intervals, graph formatting) and the soil, water, gas and
fluid compressibility classes come from [gfp_prog_tools](https://github.com/gfp96/gfp_prog_tools):

```
pip install -r requirements.txt
```

or, with a local clone of gfp_prog_tools at `%USERPROFILE%\gfp_prog_tools` (edits take effect immediately):

```
pip install -e %USERPROFILE%\gfp_prog_tools
```

Import them with `from gfp_prog_tools import ...` and `from gfp_prog_tools.soils import ...`.
