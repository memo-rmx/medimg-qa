from medimg_kaggle.catalog import CatalogError, get_model, list_models, mcp_tools


def test_list_models_has_medmlx_and_new_entries():
    models = list_models()
    assert len(models) >= 21
    ids = [m["id"] for m in models]
    assert len(ids) == len(set(ids))


def test_every_model_has_required_fields():
    required = {
        "id",
        "medmlx_package",
        "name",
        "modality",
        "task",
        "upstream_repo",
        "weights_source",
        "license_code",
        "license_weights",
        "license_flags",
        "approx_vram_gb",
        "pip_install",
        "notes",
    }
    for entry in list_models():
        missing = required - entry.keys()
        assert not missing, f"{entry.get('id')} missing {missing}"
        assert isinstance(entry["license_flags"], list)
        for flag in entry["license_flags"]:
            assert flag in {"non_commercial", "gated", "custom", "none"}


def test_get_model_known_id():
    entry = get_model("totalsegmentator")
    assert entry["upstream_repo"] == "https://github.com/wasserth/TotalSegmentator"
    assert entry["pip_install"] == "pip install TotalSegmentator"


def test_get_model_unknown_id_raises():
    try:
        get_model("does-not-exist")
    except CatalogError:
        pass
    else:
        raise AssertionError("expected CatalogError")


def test_mcp_tools_listed():
    tools = mcp_tools()
    assert "run_model" in tools
    assert "list_models" in tools
    assert len(tools) == 16
