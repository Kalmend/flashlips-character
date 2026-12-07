"""
The host's preprocessing setup script (scripts/deployment/host_files/preprocessing_env.py)
and the job environment it shares with the run launcher (flash-lips-launch.sh).
"""

import importlib.util
import re

import pytest

from flash_lips.scripts.deployment import ec2_config

_SCRIPT = ec2_config.HOST_FILES_DIR / "preprocessing_env.py"
_LAUNCHER = ec2_config.HOST_FILES_DIR / ec2_config.LAUNCH_SCRIPT


@pytest.fixture(scope="module")
def env_script():
    spec = importlib.util.spec_from_file_location("preprocessing_env", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _launcher_exports() -> dict[str, str]:
    """NAME -> value of each `export NAME="$ROOT/..."` line of the launcher."""
    text = _LAUNCHER.read_text(encoding="utf-8")
    return dict(re.findall(r'^export (\w+)="\$ROOT/([^"$]+)"', text, flags=re.MULTILINE))


class TestJobEnvironment:
    def test_launcher_sets_the_same_folders(self, env_script):
        exports = _launcher_exports()
        for name, rel in {**env_script.JOB_DIRS, **env_script.JOB_FILES}.items():
            assert exports.get(name) == rel, name

    def test_launcher_puts_the_gl_folder_first_on_ld_library_path(self, env_script):
        text = _LAUNCHER.read_text(encoding="utf-8")
        assert f'export LD_LIBRARY_PATH="$ROOT/{env_script.GL_LIB_DIR}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"' in text

    def test_job_env_keeps_everything_under_root(self, env_script):
        env = env_script.job_env("/r", base={"LD_LIBRARY_PATH": "/opt/x", "PATH": "/usr/bin"})
        for name in (*env_script.JOB_DIRS, *env_script.JOB_FILES):
            assert env[name].startswith("/r/"), name
        assert env["LD_LIBRARY_PATH"] == f"/r/{env_script.GL_LIB_DIR}:/opt/x"
        assert env["PATH"] == "/usr/bin"

    def test_job_env_without_previous_ld_library_path(self, env_script):
        env = env_script.job_env("/r", base={})
        assert env["LD_LIBRARY_PATH"] == f"/r/{env_script.GL_LIB_DIR}"


class TestGlPackages:
    def test_glvnd_installed(self, env_script):
        installed = {"libglvnd0": "1.7.0-1build1", "libegl1": "1.7.0-1build1"}
        assert env_script.gl_package_specs(installed.get) == ["libgles2=1.7.0-1build1"]

    def test_egl_missing(self, env_script):
        installed = {"libglvnd0": "1.7.0-1build1"}
        assert env_script.gl_package_specs(installed.get) == ["libgles2=1.7.0-1build1", "libegl1=1.7.0-1build1"]

    def test_nothing_installed(self, env_script):
        assert env_script.gl_package_specs(lambda p: None) == ["libgles2", "libglvnd0", "libegl1"]


def test_audio_check_passes_here(env_script, tmp_path):
    """The host's audio check needs only the venv's packages, so it runs on any machine."""
    detail = env_script.check_audio(tmp_path)
    assert f"at {env_script.CHECK_TARGET_RATE} Hz" in detail
