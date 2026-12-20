"""Compute context: deterministic kernels (ADR-002, ADR-003).

Kernel registry. The repo numbers kernels in the order they landed; each kernel module's docstring
opens with its number, and ``tests/test_kernel_registry.py`` keeps this table, the docstrings and the
README in step.

=====  ==============================  ===========================================================
 No.   Module                          Kernel
=====  ==============================  ===========================================================
 #1    ``isochrone_diff``              Isochrone Diff (Product 01, G-201)
 #2    ``two_sfca``                    Two-Step Floating Catchment Area (Product 01, G-301)
 #3    ``wildfire_mitigation``         wildfire mitigation documentation (Product 02, G-302)
 #4    ``embedding_delta``             AlphaEarth embedding delta (Product 03, G-303; Product 05)
 #5    ``p06_attribution``             upwind sector-cone attribution (Product 06, G-403)
=====  ==============================  ===========================================================

Board numbering: the G-204 kit and the task board call the embedding-delta kernel "Kernel #3". It
landed after ``wildfire_mitigation`` had taken #3, so in this repo it is #4. ``BOARD_ALIASES`` maps
the board's name to the repo's; module names and imports are unchanged.
"""

KERNEL_REGISTRY: dict[int, str] = {
    1: "spine.compute.isochrone_diff",
    2: "spine.compute.two_sfca",
    3: "spine.compute.wildfire_mitigation",
    4: "spine.compute.embedding_delta",
    5: "spine.compute.p06_attribution",
}

# Task-board name -> repo kernel number.
BOARD_ALIASES: dict[str, int] = {"G-204 Kernel #3 (embedding delta)": 4}
