"""Tests of the case preview drawing and the off-screen renderer."""

import asyncio
import base64

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from src.ui import forms, render
from src.ui.preview import (
    WALL_STYLES,
    body_outline,
    draw_case_preview,
    preview_size,
    support_polygons,
)
from src.ui.state import CaseDraft

PNG = b"\x89PNG"


def _png(url: str) -> bytes:
    assert url.startswith("data:image/png;base64,")
    return base64.b64decode(url.split(",", 1)[1])


@pytest.mark.parametrize("name", sorted(forms.example_cases()))
def test_preview_draws_examples(name):
    draft = CaseDraft.example(name)
    result = draft.validate()
    url = render.render_axes(
        draw_case_preview, draft.data, result.setup, figsize=preview_size(draft.data)
    )
    assert _png(url).startswith(PNG)


def test_preview_draws_invalid_draft():
    draft = CaseDraft.example()
    draft.data["domain"]["length"] = None
    draft.bodies[0]["geometry"]["diameter"] = "x"
    draft.data["boundaries"]["top"] = "unknown"
    assert _png(render.render_axes(draw_case_preview, draft.data, None)).startswith(PNG)


@pytest.mark.parametrize("top", sorted(WALL_STYLES))
def test_wall_line_styles(top):
    draft = CaseDraft.example()
    draft.data["boundaries"]["top"] = top
    fig = Figure()
    ax = fig.add_subplot()
    draw_case_preview(ax, draft.data)
    height = draft.data["domain"]["height"]
    walls = [
        line
        for line in ax.get_lines()
        if np.allclose(line.get_ydata(), height) and len(line.get_ydata()) == 2
    ]
    assert walls
    assert walls[0].get_linestyle() == WALL_STYLES[top]


def test_cylinder_outline_bounds():
    body = CaseDraft.example().bodies[0]
    body["position"] = [0.05, 0.02]
    pts = body_outline(body)
    assert pts is not None
    assert np.allclose(pts[0], pts[-1])
    np.testing.assert_allclose(pts.min(axis=0), [0.045, 0.015], atol=1e-6)
    np.testing.assert_allclose(pts.max(axis=0), [0.055, 0.025], atol=1e-6)
    assert body_outline({"geometry": {"type": "Nope"}}) is None


def test_support_polygons_rotate_with_body():
    body = CaseDraft.example().bodies[0]
    body["structure"]["supports"] = [
        {"type": "ClampCircle", "center": [0.003, 0.0], "radius": 0.001}
    ]
    body["angle_of_attack"] = 90.0  # positive AoA pitches the nose up: x -> -y
    (poly,) = support_polygons(body)
    centre = poly[:-1].mean(axis=0)
    x, y = body["position"]
    np.testing.assert_allclose(centre, [x, y - 0.003], atol=1e-5)


def test_preview_size_follows_aspect():
    wide = preview_size({"domain": {"length": 1.0, "height": 0.1}})
    tall = preview_size({"domain": {"length": 1.0, "height": 1.0}})
    assert wide[1] < tall[1] <= 6.0
    assert preview_size({})[1] >= 2.5


def test_render_closes_figures():
    before = plt.get_fignums()

    def build():
        fig = plt.figure()
        fig.add_subplot().plot([0, 1])
        return fig

    assert _png(render.render_figure(build)).startswith(PNG)
    assert asyncio.run(render.arender_axes(lambda ax: ax.plot([1, 2])))
    assert plt.get_fignums() == before


def test_live_field_render():
    draft = CaseDraft.example()
    result = draft.validate()
    setup = result.setup
    mask = render.solid_mask(result.case, setup)
    assert mask.shape == (setup.nx, setup.ny) and mask.any()
    u = np.zeros((2, setup.nx, setup.ny))
    u[0] = 0.05
    for quantity in ("speed", "vorticity"):
        url = render.render_axes(render.draw_live_field, u, setup, quantity, mask)
        assert _png(url).startswith(PNG)
