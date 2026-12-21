"""Tests of the UI form schema and the editable case draft."""

import json

import pytest

from src.physics.case.body import GEOMETRY_LENGTHS, SUPPORT_LENGTHS
from src.physics.case.spec import CaseSpec
from src.ui import forms
from src.ui.state import CaseDraft


@pytest.mark.parametrize("name", sorted(forms.example_cases()))
def test_examples_round_trip(name):
    draft = CaseDraft.example(name)
    result = draft.validate()
    assert result.ok, result.errors
    parsed = CaseSpec.from_dict(json.loads(draft.to_json()))
    assert result.case.to_dict() == parsed.to_dict()
    assert CaseDraft.load(draft.to_json()).data == draft.data


def test_load_bytes_and_path():
    path = forms.example_cases()["cylinder_channel_water"]
    assert CaseDraft.load(path).data == CaseDraft.load(path.read_bytes()).data


def test_draft_is_a_copy():
    a = CaseDraft.example()
    b = CaseDraft.example()
    a.bodies[0]["name"] = "changed"
    assert b.bodies[0]["name"] != "changed"


@pytest.mark.parametrize("kind", sorted(forms.GEOMETRY_FIELDS))
def test_add_body_is_valid(kind):
    draft = CaseDraft.example()
    body = draft.add_body(kind)
    body["position"] = [0.12, 0.02]
    assert body["name"] not in {b["name"] for b in draft.bodies[:-1]}
    assert body["geometry"]["type"] == kind
    result = draft.validate()
    assert result.ok, result.errors


def test_duplicate_and_remove_body():
    draft = CaseDraft.example()
    copy = draft.duplicate_body(0)
    assert len(draft.bodies) == 2
    assert copy["name"] != draft.bodies[0]["name"]
    assert copy["position"][0] == pytest.approx(draft.bodies[0]["position"][0] + 0.02)
    assert draft.validate().ok
    draft.remove_body(1)
    assert len(draft.bodies) == 1


def test_supports_edit():
    draft = CaseDraft.example()
    supports = draft.bodies[0]["structure"]["supports"]
    draft.add_support(0, "ClampBox")
    assert supports[-1]["type"] == "ClampBox"
    draft.set_support_type(0, len(supports) - 1, "ClampCircle")
    support = supports[-1]
    CaseDraft.set_support_value(support, "center_y", 0.001)
    assert support["center"][1] == 0.001
    assert CaseDraft.support_value(support, "center_y") == 0.001
    assert draft.validate().ok
    draft.remove_support(0, len(supports) - 1)
    assert len(supports) == 1


def test_structure_and_material():
    draft = CaseDraft.example()
    material = draft.bodies[0]["structure"]["material"]
    assert CaseDraft.material_choice(material) == "pla"
    draft.set_material(0, forms.CUSTOM_MATERIAL)
    custom = draft.bodies[0]["structure"]["material"]
    assert CaseDraft.material_choice(custom) == forms.CUSTOM_MATERIAL
    assert custom["youngs_modulus"] > 0
    assert draft.validate().ok
    draft.set_structure(0, False)
    assert draft.bodies[0]["structure"] is None
    assert draft.validate().ok
    draft.set_structure(0, True)
    assert draft.bodies[0]["structure"]["supports"]


def test_fluid_choice():
    draft = CaseDraft.example()
    assert draft.fluid_choice() == "water"
    draft.set_fluid("custom")
    assert draft.fluid_choice() == "custom"
    draft.data["fluid"]["kinematic_viscosity"] = 2e-6
    assert draft.validate().ok
    draft.set_fluid("air")
    assert draft.fluid_choice() == "air"


def test_naca_code():
    draft = CaseDraft.example()
    draft.set_geometry_type(0, "NACA4")
    draft.set_naca_code(0, "0012")
    geometry = draft.bodies[0]["geometry"]
    assert forms.naca_code(geometry) == "0012"
    assert forms.naca_parameters("2412") == {"m": 0.02, "p": 0.4, "t": 0.12}
    with pytest.raises(ValueError):
        forms.naca_parameters("12")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.data["domain"].update(length=-1), "domain"),
        (lambda d: d.bodies[0].update(position=[1.0, 0.02]), "inside the domain"),
        (lambda d: d.duplicate_body(0).update(name="cylinder"), "unique"),
        (lambda d: d.data["inflow"].update(velocity=2.0), "re_override"),
        (lambda d: d.data["numerics"].pop("cells_per_length"), None),
    ],
)
def test_validate_errors(edit, message):
    draft = CaseDraft.example()
    edit(draft)
    result = draft.validate()
    if message is None:  # a missing optional value falls back to its default
        assert result.ok
        return
    assert not result.ok
    assert message in result.errors[0].lower() or message in result.errors[0]


def test_run_settings_are_cleaned():
    draft = CaseDraft.example()
    run = draft.data["numerics"]["run"]
    run["max_steps"] = 5000.0
    run["window"] = None
    result = draft.validate()
    assert result.ok, result.errors
    assert result.case.numerics.run.max_steps == 5000
    assert isinstance(result.case.numerics.run.max_steps, int)


def test_form_schema_matches_spec():
    assert {k: {f.key for f in v} for k, v in forms.GEOMETRY_FIELDS.items()} == {
        k: set(v) for k, v in GEOMETRY_LENGTHS.items()
    }
    renamed = {"center_x": "center", "center_y": "center"}
    fields = forms.SUPPORT_FIELDS.items()
    assert {k: {renamed.get(f.key, f.key) for f in v} for k, v in fields} == {
        k: set(v) for k, v in SUPPORT_LENGTHS.items()
    }


@pytest.mark.parametrize(
    "field",
    forms.NUMERICS_FIELDS + forms.RUN_FIELDS + forms.MATERIAL_FIELDS,
    ids=lambda f: f.key,
)
def test_inputs_have_help(field):
    assert len(field.help) > 20


def test_summary_rows_have_help():
    setup = CaseDraft.example().validate().setup
    assert setup is not None
    assert {label for label, _ in setup.rows()} <= set(forms.SUMMARY_HELP)


def test_option_help_names_every_option():
    for options, text in (
        (forms.WALL_OPTIONS, forms.WALL_HELP),
        (forms.OUTLET_OPTIONS, forms.OUTLET_HELP),
        (forms.INLET_OPTIONS, forms.PROFILE_HELP),
        (forms.MODE_OPTIONS, forms.MODE_HELP),
    ):
        for label in options.values():
            assert label in text


def test_re_override_note():
    assert forms.re_override_note(100.0, 100.0) is None
    assert forms.re_override_note(100.0, 1.3e5) == "Re override: 100 instead of 1.3e+05"
