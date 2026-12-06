from mtd.utils.env import env_info


def test_env_info_records_versions_and_commit():
    info = env_info()
    for key in ("python", "torch", "cuda", "gpu", "packages", "git_commit", "git_dirty"):
        assert key in info
    assert "ultralytics" in info["packages"]
