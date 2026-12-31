from ash.interfaces.interface_ORCA import ICE_WF_CFG_CI_size


def test_ice_cfgs_old_format(tmp_path):
    output = tmp_path / "ice.out"
    output.write_text(
        "  # of generator configurations         ...     15 (NEW=1 (CREF=18))\n"
        "  # of configurations after S+D         ...   3089\n"
        "  Selecting from the generated configurations  ...    # of configurations after Selection  ...    966\n"
    )
    assert ICE_WF_CFG_CI_size(str(output)) == (15, 966, 3089)


def test_ice_cfgs_orca7_format(tmp_path):
    #H2 with ORCA 7.0.0: the CI solver ends with 82 CSFs, one per CFG
    output = tmp_path / "ice.out"
    output.write_text(
        "      N_CFG (generators) = 1\n      N_CFG (selected)   = 76\n"
        "      N_CFG (generators) = 16\n      N_CFG (selected)   = 5\n"
        "      N_CFG (generators) = 17\n      N_CFG (selected)   = 0\n"
    )
    assert ICE_WF_CFG_CI_size(str(output)) == (17, 82, 0)
