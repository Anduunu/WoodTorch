import re
import struct

import pytest
import torch

from woodtorch import Tool, tools
from woodtorch.cad import load_model, triangles_are_current
from woodtorch.guides import GUIDES, Guide
from woodtorch.mesh import block, vector
from woodtorch.project import CutStep, JoinStep, Task
from woodtorch.instructions._caption import _caption
from woodtorch.render import Camera, Item, Measure, paint


def every_tool():
    found, waiting = [], [Tool]
    while waiting:
        kinds = waiting.pop().__subclasses__()
        waiting += kinds
        found += [kind for kind in kinds if hasattr(kind, "cad")]
    return found


@pytest.mark.parametrize("tool", every_tool(), ids=lambda tool: tool.__name__)
def test_every_tool_is_ready_to_draw(tool):
    assert tool.name and tool.use
    assert tool.cad.exists()
    assert triangles_are_current(tool.cad), "Run python scripts/make_tool_models.py"
    assert load_model(tool.cad)


def test_benches_match_their_models():
    for bench in (tools.FoldingWorkbench, tools.Table):
        parts = load_model(bench.cad)
        top = [mesh for label, mesh in parts.items() if "jaw" in label or label == "top"]
        points = torch.cat([mesh.points for mesh in top])
        size = points.amax(0) - points.amin(0)
        expected = vector(bench.top_length, bench.top_width, bench.top_thickness)
        torch.testing.assert_close(size, expected)
        assert points[:, 2].max() == pytest.approx(0)


def test_the_band_saw_matches_its_model():
    parts = load_model(tools.BandSaw.cad)
    bounds = {label: mesh.bounds for label, mesh in parts.items()}
    assert bounds["blade"][0][1].item() == pytest.approx(0) and bounds["table"][1][2].item() == pytest.approx(0)
    fence, column = bounds["fence"], bounds["column"]
    assert fence[1][0].item() == pytest.approx(-100) and bounds["table"][0][2] < 0 < fence[0][2]
    # There is room for the whole fence to slide as far as it is said to.
    assert tools.BandSaw.fence_reach + (fence[1] - fence[0])[0] <= -column[1][0]
    # The guides slide up until they meet the housing above them.
    housing = parts["housings"].points[:, 2]
    low, high = bounds["guides"]
    assert housing[housing > 0].min() - (high - low)[2] >= tools.BandSaw.max_thickness


def test_a_custom_model_can_be_read(tmp_path):
    build123d = pytest.importorskip("build123d")
    path = tmp_path / "my_saw.step"
    build123d.export_step(build123d.Box(10, 20, 30), path)
    saw = tools.TenonSaw(0.8, cad=path)
    (mesh,) = load_model(saw.cad).values()
    torch.testing.assert_close(mesh.points.amax(0), vector(5, 10, 15))


def test_near_things_hide_far_things():
    low = Item(block((0, 0, 0), (100, 100, 10), (1, 0, 0)), "low")
    high = Item(block((-50, -50, 50), (150, 150, 60), (0, 1, 0)), "high")
    camera = Camera(high.mesh.points, 80, 60, margin=5, smallest=1, towards=(0, -0.01, 1))
    png, spots = paint([low, high], camera)
    assert struct.unpack(">II", png[16:24]) == (160, 120)
    assert set(spots) == {"high"}


def test_pictures_come_out_the_same_every_time():
    board = Item(block((0, 0, 0), (100, 40, 10), (0.9, 0.7, 0.4)), "A", look="wood")
    camera = Camera(board.mesh.points, 80, 60)
    first, second = (paint([board], camera, floor=0.0)[0] for _ in range(2))
    assert first == second


def test_an_unknown_look_is_refused():
    with pytest.raises(ValueError, match="look must be"):
        Item(block((0, 0, 0), (1, 1, 1), (1, 1, 1)), look="shiny")


def test_measurements_in_captions_are_in_plain_type():
    assert _caption("Mark 71 mm & stop.") == (
        'Mark <span class="size">71 mm</span> &amp; stop.'
    )


def test_every_operation_has_a_guide():
    assert set(GUIDES) == {CutStep, JoinStep, Task}


def test_a_guide_must_prepare_and_perform():
    class Lazy(Guide):
        def title(self): return "Lazy"
        def needs(self): return []
        def prepare(self): return []
        def perform(self): return []
        def check(self): return None

    class Shop:
        tools = tools.Toolbox()

    with pytest.raises(ValueError, match="must both prepare and perform"):
        Lazy(Shop(), None).card()


def test_a_numbered_mark_never_hides_a_measurement():
    camera = Camera(torch.stack([vector(0, 0, 0), vector(600, 180, 0)]), 400, 300)
    start, end, side = vector(20, 40, 0), vector(0, 40, 0), vector(0, 1, 0)

    def label(avoid):
        drawn = Measure(start, end, side, "20 mm", avoid=avoid).draw(camera)
        x, y = re.search(r'<text x="([\d.]+)" y="([\d.]+)"', drawn).groups()
        return float(x), float(y)

    hidden = label([])
    x, y = camera.spot(vector(20, 80, 0))
    assert abs(hidden[0] - x) < 40  # Without knowing about the mark, they would overlap.
    assert label([vector(20, 80, 0)]) != hidden
