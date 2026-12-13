from naming import arm_rel_from_folder, run_folder_name


def test_round_trip():
    assert run_folder_name("03_shap_plus_huim") == "03_shap_plus_huim"
    assert run_folder_name("followups/09_encoding_swap") == "followups__09_encoding_swap"
    for arm in ("03_shap_plus_huim", "followups/09_encoding_swap", "06_1_llm_top5_datafree"):
        assert arm_rel_from_folder(run_folder_name(arm)) == arm
