# Tutorial (interactive notebook)

A live, editable [marimo](https://marimo.io) notebook, embedded via the
[marimo.app](https://marimo.app) playground.

For a worked example with experimental stereo and high-speed planar PIV, see the
[uPrime pipe-expansion notebook](uprime_pipe_expansion.md).

!!! note "From the original PIVPy tutorial"
    This is what the classic `averf()` + `showf()` workflow produced -- a
    colored quiver plot of a mean flow field, computed by averaging a
    directory of `.vec` files. Recovered from PIVPy's very first (2014-2019)
    documentation site; try reproducing something similar in the notebook
    below.

    ![Colored quiver plot of an averaged PIV flow field](classic_tutorial_output.png)

/// marimo-embed-file
    filepath: docs/source/tutorial.py
    height: 800px
    mode: edit
    show_source: "false"
///
