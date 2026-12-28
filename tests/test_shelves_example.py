"""Checks that the shelves example fits together."""

from itertools import combinations

import pytest
import torch
from shelves import build

from woodtorch import Suitability, instructions_html


@pytest.fixture(scope="module")
def shelves():
    return build()


def penetration(a, b):
    """How far two solid parts overlap, in mm. Zero or less means they don't."""
    normals = [face.normal for part in (a, b) for face in part.faces.values()]
    sides = [
        [(f.corners.roll(-1, 0) - f.corners) for f in part.faces.values()] for part in (a, b)
    ]
    edges_a, edges_b = (torch.cat(s) for s in sides)
    crossed = torch.linalg.cross(edges_a[:, None], edges_b[None]).reshape(-1, 3)
    crossed = crossed[crossed.norm(dim=-1) > 1e-6]
    axes = torch.nn.functional.normalize(torch.cat([torch.stack(normals), crossed]), dim=-1)
    spans_a, spans_b = a.corners @ axes.T, b.corners @ axes.T
    overlap = torch.minimum(spans_a.amax(0), spans_b.amax(0)) - torch.maximum(
        spans_a.amin(0), spans_b.amin(0)
    )
    return overlap.min().item()


def test_parts_do_not_pass_through_each_other(shelves):
    for (name_a, a), (name_b, b) in combinations(shelves.parts.items(), 2):
        assert penetration(a, b) < 0.001, f"{name_a} overlaps {name_b}"


def test_overall_size(shelves):
    corners = torch.cat([part.corners for part in shelves.parts.values()])
    expected = torch.tensor([600.0, 250.0, 700.0], dtype=torch.float64)
    torch.testing.assert_close(corners.amin(0), torch.zeros_like(expected), atol=1e-6, rtol=0)
    torch.testing.assert_close(corners.amax(0), expected)


def test_every_joint_is_good(shelves):
    connections = [c for step in shelves.joins for c in step.connections]
    assert len(connections) == 16
    for connection in connections:
        assert connection.advice.worst is Suitability.GOOD, f"{connection.a}: {connection.advice}"


def test_instructions_have_a_drawing_for_every_step(shelves):
    page = instructions_html(shelves)
    steps = page.split('<section class="step">')[1:]
    assert len(steps) == len(shelves.steps) == 16
    assert all("<svg" in step for step in steps)
    assert "12 &times; wood screw, 4 &times; 35 mm" in page
    assert "8 &times; wood screw, 4 &times; 50 mm" in page
    assert "Measure 700 mm from the end" in steps[0]
    assert "&times;2" in steps[0]
    assert "160 mm from the bottom end, 20 mm in from the front edge" in steps[8]
    assert "&times;2, mirrored" in steps[8]