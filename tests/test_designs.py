"""Designs that are made to measure: how they are found, what can be chosen, and changing one thing at a time."""

import sys
from types import SimpleNamespace

import pytest
import torch
from made_to_measure import BETTER, DESIGN, SIMPLE, slatted_stand

from woodtorch import build_project, clashes, missing_tools
from woodtorch.designs import CountChoice, SizeChoice, WoodChoice, find_designs, resize
from woodtorch.guides import TaskGuide, Workshop
from woodtorch.plan import edit_plan, plan_text, read_plan, renew_plan
from woodtorch.tools import Toolbox

SIZES = {"timber_thickness": 19, "timber_width": 38, "across": 300, "slats": 12}
PLAN = {"name": "Mine", "design": "slatted_stand", "sizes": SIZES}


def test_designs_come_from_packages_and_a_broken_one_does_not_hide_the_others(monkeypatch):
    def broken():
        raise ImportError("no module named 'missing'")

    offered = [SimpleNamespace(name=name, value=name, load=load) for name, load in (("bad", broken), ("odd", lambda: 3), ("stand", lambda: DESIGN))]
    groups = []
    monkeypatch.setattr(sys.modules[find_designs.__module__], "entry_points", lambda group: groups.append(group) or offered)
    with pytest.warns(UserWarning) as warned:
        assert find_designs.__wrapped__() == {"stand": DESIGN}
    assert groups == ["woodtorch.designs"] and ["'bad'" in str(one.message) or "isn't a Design" in str(one.message) for one in warned] == [True, True]


def test_a_design_that_is_not_installed_is_named():
    with pytest.raises(ValueError, match="'boat' isn't installed on this computer.*slatted_stand"):
        build_project({"name": "Mine", "design": "boat"})


def test_a_design_says_what_can_be_chosen():
    worked = DESIGN.work_out()
    assert DESIGN.title and DESIGN.about and set(worked.values) == set(DESIGN.sizes)
    for choice in DESIGN.choices:
        if isinstance(choice, SizeChoice):
            least, most = worked.ranges[choice.name]
            assert least < worked.values[choice.name] < most
            for size in (least, most):
                assert DESIGN.work_out(**{choice.name: size}).values[choice.name] == size
        elif isinstance(choice, CountChoice):
            assert worked.values[choice.name] in worked.options[choice.name]
        else:
            assert isinstance(choice, WoodChoice) and choice.suits(*worked.woods[choice.length][:2]) and not choice.suits(300, 400)


@pytest.mark.parametrize("sizes", [{}, {"length": 200, "across": 200}, {"length": 1100, "across": 600, "timber_thickness": 25, "timber_width": 90, "timber_length": 3000}])
def test_the_example_can_be_built_with_either_kit(sizes):
    for toolbox in (SIMPLE, BETTER):
        project = slatted_stand(toolbox=toolbox, **sizes)
        project.check()
        assert not clashes(project.parts, tolerance=0.01) and not missing_tools(project)
        corners = torch.cat([part.corners for part in project.parts.values()])
        assert (corners.amin(0).tolist(), corners.amax(0).tolist()) == (pytest.approx([0, 0, 0]), pytest.approx([sizes.get("length", 600), sizes.get("across", 300), 2 * sizes.get("timber_thickness", 19)]))
        shop = Workshop(project)
        for task in project.tasks:
            assert TaskGuide(shop, task).card().actions
            assert all(tool in project.kit for way in task.techniques(project.kit) for tool in way.tools)


def test_other_tools_change_the_method_but_no_size():
    simple, better = (slatted_stand(toolbox=toolbox) for toolbox in (SIMPLE, BETTER))
    ways = [[way.tools for way in project.tasks[0].techniques(project.kit)] for project in (simple, better)]
    assert "saw" in ways[0][0] and "mitre_saw" in ways[1][0]
    assert [task.cuts for task in simple.tasks] == [task.cuts for task in better.tasks]


def test_it_can_be_designed_without_any_tools_and_says_what_is_missing():
    project = slatted_stand(toolbox=Toolbox(bench=None, clamp=None, drill=None, screwdriver=None, bits=None))
    said = " ".join(str(one) for one in missing_tools(project))
    assert "drill bits" in said and "Drill the slats" in said


def test_changing_one_side_leaves_the_others():
    # Its length was left out, so it is now written down.
    assert resize(DESIGN, SIZES, {"across": 400}) == {**SIZES, "across": 400, "length": 600}


def test_a_number_that_no_longer_fits_is_worked_out_again():
    longer = resize(DESIGN, SIZES, {"length": 1000})
    assert "slats" not in longer and DESIGN.work_out(**longer).values["slats"] == 20
    assert resize(DESIGN, SIZES, {"length": 650})["slats"] == 12  # This one still does.
    assert "slats" not in resize(DESIGN, SIZES, {"slats": None})
    with pytest.raises(ValueError, match="Use 10 to 14"):
        resize(DESIGN, SIZES, {"slats": 5})  # But not if they asked for it.


def test_other_wood_keeps_the_size():
    wider = resize(DESIGN, SIZES, {"timber_thickness": 25, "timber_width": 45, "timber_length": 3600})
    assert (wider["length"], wider["across"]) == (600, 300)
    with pytest.raises(ValueError, match="30 to 100 mm wide"):
        resize(DESIGN, SIZES, {"timber_width": 200})


def test_sizes_that_do_not_work_can_be_put_right():
    assert resize(DESIGN, {"across": 20}, {"across": 400}) == {"across": 400}
    with pytest.raises(ValueError, match="no size called 'depth'"):
        resize(DESIGN, SIZES, {"depth": 400})


def test_a_plan_that_names_a_design_is_edited_saved_and_built():
    edited = edit_plan(PLAN, name="Longer", sizes={"length": "2 * 400", "slats": None})
    assert edited == {"name": "Longer", "design": "slatted_stand", "sizes": {"timber_thickness": 19, "timber_width": 38, "across": 300, "length": 800}}
    assert PLAN["sizes"] is SIZES and "slats" in SIZES
    assert len(build_project(read_plan(plan_text(edited))).parts) == 2 + 16


def test_an_old_plan_is_made_to_suit_its_design_as_it_is_now():
    assert renew_plan(PLAN) == PLAN and renew_plan({"name": "Plain", "sizes": {"wide": 3}}) == {"name": "Plain", "sizes": {"wide": 3}}
    # A size that it no longer has, and a number that it no longer allows.
    old = {**PLAN, "sizes": {**SIZES, "length": 600, "feet": 4}}
    assert renew_plan(old)["sizes"] == {**SIZES, "length": 600}
    assert renew_plan({**old, "sizes": {**old["sizes"], "slats": 40}})["sizes"] == {name: value for name, value in {**SIZES, "length": 600}.items() if name != "slats"}
    hopeless = {**PLAN, "sizes": {"across": 5000}}
    assert renew_plan(hopeless) == hopeless  # Building it says what is wrong.
