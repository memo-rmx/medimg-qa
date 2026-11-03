from medimg_kaggle.catalog import CatalogError, get_model, list_models, mcp_tools


def test_list_models_has_medmlx_and_new_entries():
    models = list_models()
    assert len(models) >= 49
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


# Entradas agregadas 2026-11-03 (modo pruebas): id -> archivo de modalidad.
NEW_ENTRIES = {
    "ark_plus": "rx",
    "rad_dino": "rx",
    "chexzero": "rx",
    "merlin": "tc",
    "ct_fm": "tc",
    "sybil": "tc",
    "nndetection": "tc",
    "sam_med3d": "tc",
    "echoprime": "eco",
}


def _ids_in(modality_file: str) -> set[str]:
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[1] / "models" / "catalog" / f"{modality_file}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {m["id"] for m in data["models"]}


def test_new_entries_in_their_modality_file():
    for model_id, modality_file in NEW_ENTRIES.items():
        assert model_id in _ids_in(modality_file), f"{model_id} not in {modality_file}.yaml"


def test_new_entries_enabled_for_testing_with_license_notes():
    for model_id in NEW_ENTRIES:
        entry = get_model(model_id)
        # Modo pruebas: habilitadas y sin bloqueo por licencia.
        assert entry["default_enabled"] is True, model_id
        assert "gated" not in entry["license_flags"], model_id
        assert "non_commercial" not in entry["license_flags"], model_id
        # La licencia queda como nota informativa con fuentes.
        sources = entry["license_sources"]
        assert isinstance(sources, list) and sources, model_id
        assert all(s.startswith("https://") for s in sources), model_id
        assert "license_verified" in entry, model_id
        assert "Evidencia" in entry["notes"], model_id


def test_mirai_not_in_catalog():
    ids = {m["id"].lower() for m in list_models()}
    names = " ".join(m["name"].lower() for m in list_models())
    assert "mirai" not in ids
    assert "mirai" not in names


def test_new_entries_upstream_repos():
    assert get_model("ark_plus")["upstream_repo"] == "https://github.com/jlianglab/Ark"
    assert get_model("merlin")["upstream_repo"] == "https://github.com/StanfordMIMI/Merlin"
    assert get_model("sybil")["upstream_repo"] == "https://github.com/reginabarzilaygroup/Sybil"
    assert get_model("chexzero")["upstream_repo"] == "https://github.com/rajpurkarlab/CheXzero"
    assert get_model("echoprime")["upstream_repo"] == "https://github.com/echonet/EchoPrime"
    assert get_model("nndetection")["upstream_repo"] == "https://github.com/MIC-DKFZ/nnDetection"
    assert get_model("sam_med3d")["upstream_repo"] == "https://github.com/uni-medical/SAM-Med3D"
