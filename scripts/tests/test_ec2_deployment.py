"""
Unit tests for the EC2 training-host tooling (scripts/deployment/ec2*.py, env_file.py,
host_files/host_report.py) and the SSH layer it shares with the RunPod path.

boto3, SSH, git push and rclone are mocked; snapshot tests use a throwaway git repo.
"""

import importlib.util
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from flash_lips.scripts.deployment import ec2 as cli
from flash_lips.scripts.deployment import ec2_config, ec2_host, ec2_manager, ec2_transfer, env_file, ssh_client
from flash_lips.scripts.deployment.ec2_config import EC2Settings, RemoteLayout
from flash_lips.scripts.deployment.ec2_host import SshTarget
from flash_lips.scripts.deployment.ec2_manager import AwsCredentialsError, Ec2Hosts, HostState

_HOST_REPORT_PATH = ec2_config.HOST_FILES_DIR / ec2_config.HOST_REPORT_SCRIPT


def _settings(tmp_path: Path) -> EC2Settings:
    return EC2Settings(
        profile="default",
        region="us-east-1",
        trainers={"trainer-1": "i-0000000000000000a", "trainer-2": "i-0000000000000000b"},
        ssh_key_path=(tmp_path / "key.pem").as_posix(),
        ssh_user="ubuntu",
        remote_root="/home/ubuntu/flash_lips",
        idle_stop_minutes=1440,
    )


def _target() -> SshTarget:
    return SshTarget(name="trainer-1", ip="10.0.0.1", user="ubuntu", key_path="C:/keys/k.pem")


def _client_error(code: str, message: str = "") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "Op")


def _load_host_report():
    spec = importlib.util.spec_from_file_location("host_report", _HOST_REPORT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ===========================================================================
# .env loading (worktrees read the main checkout's .env)
# ===========================================================================

class TestEnvFile:

    def test_parse_skips_comments_and_blank_lines(self, tmp_path):
        p = tmp_path / ".env"
        p.write_text("# comment\n\nA=1\nB = two words \nnot a pair\n", encoding="utf-8")
        assert env_file.parse_dotenv(p) == {"A": "1", "B": "two words"}

    def test_missing_file_is_empty(self, tmp_path):
        assert env_file.parse_dotenv(tmp_path / ".env") == {}

    def test_worktree_reads_main_checkout_env_with_lower_priority(self, tmp_path, monkeypatch):
        main, worktree = tmp_path / "main", tmp_path / "wt"
        (main / ".git").mkdir(parents=True)
        worktree.mkdir()
        (main / ".env").write_text("FLT_A=main\nFLT_B=main\nFLT_C=main\n", encoding="utf-8")
        (worktree / ".env").write_text("FLT_A=worktree\n", encoding="utf-8")
        monkeypatch.setattr(env_file.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
            a, 0, stdout=str(main / ".git") + "\n", stderr=""))
        for key in ("FLT_A", "FLT_B", "FLT_C"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("FLT_C", "shell")

        loaded = env_file.load_dotenv(worktree)

        assert loaded == [worktree / ".env", main / ".env"]
        assert os.environ["FLT_A"] == "worktree"
        assert os.environ["FLT_B"] == "main"
        assert os.environ["FLT_C"] == "shell"

    def test_main_checkout_has_no_other_main(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        monkeypatch.setattr(env_file.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
            a, 0, stdout=str(tmp_path / ".git"), stderr=""))
        assert env_file.main_checkout_root(tmp_path) is None

    def test_not_a_git_repo(self, tmp_path, monkeypatch):
        monkeypatch.setattr(env_file.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
            a, 128, stdout="", stderr="fatal: not a git repository"))
        assert env_file.main_checkout_root(tmp_path) is None
        assert env_file.dotenv_paths(tmp_path) == [tmp_path / ".env"]


# ===========================================================================
# Settings
# ===========================================================================

class TestSettings:

    def test_parse_trainers(self):
        assert ec2_config.parse_trainers("trainer-1=i-0a, trainer-2=i-0b") == {
            "trainer-1": "i-0a", "trainer-2": "i-0b"}

    @pytest.mark.parametrize("value", ["trainer-1", "trainer-1=abc", "", "=i-0a"])
    def test_parse_trainers_rejects(self, value):
        with pytest.raises(ValueError):
            ec2_config.parse_trainers(value)

    def test_missing_keys_fail_fast(self, monkeypatch):
        monkeypatch.setattr(ec2_config, "load_dotenv", lambda: [])
        for key in ec2_config.REQUIRED_KEYS:
            monkeypatch.delenv(key, raising=False)
        with pytest.raises(ValueError, match="EC2_TRAINERS"):
            ec2_config.load_ec2_settings()

    def test_load_settings(self, monkeypatch, tmp_path):
        key = tmp_path / "k.pem"
        key.write_text("x")
        monkeypatch.setattr(ec2_config, "load_dotenv", lambda: [])
        values = {
            "AWS_PROFILE": "default", "AWS_REGION": "us-east-1",
            "EC2_TRAINERS": "trainer-1=i-0a", "EC2_SSH_KEY_PATH": str(key), "EC2_SSH_USER": "ubuntu",
            "EC2_REMOTE_ROOT": "/home/ubuntu/flash_lips/", "EC2_IDLE_STOP_MINUTES": "1440",
        }
        for k, v in values.items():
            monkeypatch.setenv(k, v)
        s = ec2_config.load_ec2_settings()
        assert s.remote_root == "/home/ubuntu/flash_lips"
        assert s.idle_stop_minutes == 1440
        assert s.instance_id("trainer-1") == "i-0a"
        with pytest.raises(ValueError, match="Unknown host"):
            s.instance_id("trainer-9")

    @pytest.mark.parametrize("name", ["ex06-a", "run_1.b", "A"])
    def test_valid_run_names(self, name):
        assert ec2_config.validate_run_name(name) == name

    @pytest.mark.parametrize("name", ["", "-x", "a/b", "a b", "../x", "x" * 65])
    def test_invalid_run_names(self, name):
        with pytest.raises(ValueError):
            ec2_config.validate_run_name(name)

    def test_layout(self):
        layout = RemoteLayout("/r")
        assert layout.run_dir("x") == "/r/runs/x"
        assert layout.run_ref("x") == "refs/flash-lips-runs/x"
        assert layout.python == "/r/venv/bin/python"


# ===========================================================================
# boto3: start / stop / describe
# ===========================================================================

def _describe_response(state="running", ip="10.0.0.1", instance_id="i-0000000000000000a"):
    return {"Reservations": [{"Instances": [{
        "InstanceId": instance_id, "State": {"Name": state}, "PrivateIpAddress": ip,
        "LaunchTime": datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc), "InstanceType": "g4dn.12xlarge",
    }]}]}


class TestEc2Hosts:

    @pytest.fixture(autouse=True)
    def _cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ec2_manager, "host_cache_file", lambda: tmp_path / "hosts.json")

    def test_describe_caches_ips(self, tmp_path):
        client = MagicMock()
        client.describe_instances.return_value = _describe_response()
        states = Ec2Hosts(_settings(tmp_path), client=client).describe(["trainer-1"])
        assert states[0].state == "running" and states[0].private_ip == "10.0.0.1"
        assert ec2_manager.load_host_ips() == {"trainer-1": "10.0.0.1"}

    def test_expired_credentials(self, tmp_path):
        client = MagicMock()
        client.describe_instances.side_effect = _client_error("ExpiredToken")
        with pytest.raises(AwsCredentialsError, match="aws-azure-login"):
            Ec2Hosts(_settings(tmp_path), client=client).describe()

    def test_start_waits_until_running(self, tmp_path):
        client = MagicMock()
        client.describe_instances.return_value = _describe_response()
        state = Ec2Hosts(_settings(tmp_path), client=client).start("trainer-1")
        client.start_instances.assert_called_once_with(InstanceIds=["i-0000000000000000a"])
        client.get_waiter.assert_called_once_with("instance_running")
        assert state.state == "running"

    def test_start_explains_vcpu_quota(self, tmp_path):
        client = MagicMock()
        client.start_instances.side_effect = _client_error("VcpuLimitExceeded", "limit of 96")
        client.describe_instances.return_value = {"Reservations": [{"Instances": [{
            "InstanceId": "i-other", "InstanceType": "g4dn.xlarge", "State": {"Name": "running"},
            "Tags": [{"Key": "Name", "Value": "Mini"}]}]}]}
        with pytest.raises(RuntimeError, match="(?s)quota.*i-other g4dn.xlarge running Mini"):
            Ec2Hosts(_settings(tmp_path), client=client).start("trainer-1")

    def test_start_explains_missing_capacity(self, tmp_path):
        client = MagicMock()
        client.start_instances.side_effect = _client_error("InsufficientInstanceCapacity", "no g7e.2xlarge")
        with pytest.raises(RuntimeError, match="(?s)InsufficientInstanceCapacity: no g7e.2xlarge.*retry later"):
            Ec2Hosts(_settings(tmp_path), client=client).start("trainer-1")
        client.get_waiter.assert_not_called()

    def test_start_with_expired_credentials(self, tmp_path):
        client = MagicMock()
        client.start_instances.side_effect = _client_error("ExpiredToken")
        with pytest.raises(AwsCredentialsError):
            Ec2Hosts(_settings(tmp_path), client=client).start("trainer-1")

    def test_stop(self, tmp_path):
        client = MagicMock()
        client.describe_instances.return_value = _describe_response(state="stopped")
        state = Ec2Hosts(_settings(tmp_path), client=client).stop("trainer-1")
        client.stop_instances.assert_called_once_with(InstanceIds=["i-0000000000000000a"])
        client.get_waiter.assert_called_once_with("instance_stopped")
        assert state.state == "stopped"

    def test_describe_reads_zone_and_vcpus(self, tmp_path):
        client = MagicMock()
        response = _describe_response()
        inst = response["Reservations"][0]["Instances"][0]
        inst["Placement"] = {"AvailabilityZone": "us-east-1b"}
        inst["CpuOptions"] = {"CoreCount": 24, "ThreadsPerCore": 2}
        client.describe_instances.return_value = response
        state = Ec2Hosts(_settings(tmp_path), client=client).describe_one("trainer-1")
        assert state.availability_zone == "us-east-1b" and state.vcpus == 48


# ===========================================================================
# boto3: set-type (instance type of a stopped host)
# ===========================================================================

_T2 = "i-0000000000000000b"
_TYPES = {
    "g4dn.12xlarge": {"InstanceType": "g4dn.12xlarge", "VCpuInfo": {"DefaultVCpus": 48},
                      "MemoryInfo": {"SizeInMiB": 196608},
                      "GpuInfo": {"Gpus": [{"Name": "T4", "Manufacturer": "NVIDIA", "Count": 4,
                                            "MemoryInfo": {"SizeInMiB": 16384}}]}},
    "g6e.xlarge": {"InstanceType": "g6e.xlarge", "VCpuInfo": {"DefaultVCpus": 4},
                   "MemoryInfo": {"SizeInMiB": 32768},
                   "GpuInfo": {"Gpus": [{"Name": "L40S", "Manufacturer": "NVIDIA", "Count": 1,
                                         "MemoryInfo": {"SizeInMiB": 46068}}]}},
}


def _fake_ec2(state="stopped", itype="g4dn.12xlarge", offered=("g6e.xlarge",), others=None):
    """A boto3 EC2 client for trainer-2 in us-east-1b; *others* are running G/VT instances."""
    current = {"type": itype}
    others = [("i-0000000000000000a", "g4dn.12xlarge", 24, "Trainer-1")] if others is None else others

    def describe_instances(**kw):
        if "InstanceIds" in kw:
            return {"Reservations": [{"Instances": [{
                "InstanceId": _T2, "State": {"Name": state}, "PrivateIpAddress": "10.0.0.2",
                "InstanceType": current["type"], "Placement": {"AvailabilityZone": "us-east-1b"},
                "CpuOptions": {"CoreCount": 24, "ThreadsPerCore": 2}}]}]}
        # The quota users: every running G/VT instance of the account, trainer-2 included.
        instances = [{"InstanceId": iid, "InstanceType": t, "State": {"Name": "running"},
                      "CpuOptions": {"CoreCount": cores, "ThreadsPerCore": 2},
                      "Tags": [{"Key": "Name", "Value": name}]} for iid, t, cores, name in others]
        if state == "running":
            instances.append({"InstanceId": _T2, "InstanceType": current["type"], "State": {"Name": "running"},
                              "CpuOptions": {"CoreCount": 24, "ThreadsPerCore": 2}})
        instances.append({"InstanceId": "i-cpu", "InstanceType": "m5.large", "State": {"Name": "running"},
                          "CpuOptions": {"CoreCount": 1, "ThreadsPerCore": 2}})
        return {"Reservations": [{"Instances": instances}]}

    def offerings(**kw):
        filters = {f["Name"]: f["Values"] for f in kw["Filters"]}
        assert kw["LocationType"] == "availability-zone" and filters["location"] == ["us-east-1b"]
        return {"InstanceTypeOfferings": [{"InstanceType": t, "LocationType": "availability-zone",
                                           "Location": "us-east-1b"}
                                          for t in filters["instance-type"] if t in offered]}

    def modify(**kw):
        current["type"] = kw["InstanceType"]["Value"]

    client = MagicMock()
    client.describe_instances.side_effect = describe_instances
    client.describe_instance_type_offerings.side_effect = offerings
    client.describe_instance_types.side_effect = lambda **kw: {
        "InstanceTypes": [_TYPES[t] for t in kw["InstanceTypes"]]}
    client.modify_instance_attribute.side_effect = modify
    return client


def _fake_quotas(value=96.0, error=None):
    quotas = MagicMock()
    if error:
        quotas.get_service_quota.side_effect = _client_error(error, "not authorized")
    else:
        quotas.get_service_quota.return_value = {"Quota": {"QuotaCode": ec2_config.GPU_VCPU_QUOTA_CODE,
                                                           "Value": value}}
    return quotas


class TestSetType:

    @pytest.fixture(autouse=True)
    def _cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ec2_manager, "host_cache_file", lambda: tmp_path / "hosts.json")

    def _hosts(self, tmp_path, client, quotas=None):
        return Ec2Hosts(_settings(tmp_path), client=client, quotas_client=quotas or _fake_quotas())

    @pytest.mark.parametrize("state", ["running", "pending", "stopping"])
    def test_refuses_unless_stopped(self, tmp_path, state):
        client = _fake_ec2(state=state)
        with pytest.raises(RuntimeError, match=f"is {state}: .*only be changed while it is stopped"):
            self._hosts(tmp_path, client).plan_type_change("trainer-2", "g6e.xlarge")
        client.describe_instance_type_offerings.assert_not_called()
        client.modify_instance_attribute.assert_not_called()

    def test_refuses_type_not_offered_in_zone(self, tmp_path):
        client = _fake_ec2(offered=())
        with pytest.raises(RuntimeError, match="g7e.2xlarge is not offered in us-east-1b.*stays g4dn.12xlarge"):
            self._hosts(tmp_path, client).plan_type_change("trainer-2", "g7e.2xlarge")
        client.modify_instance_attribute.assert_not_called()

    def test_plan_reads_types_and_quota(self, tmp_path):
        quotas = _fake_quotas()
        change = self._hosts(tmp_path, _fake_ec2(), quotas).plan_type_change("trainer-2", "g6e.xlarge")
        quotas.get_service_quota.assert_called_once_with(ServiceCode="ec2", QuotaCode=ec2_config.GPU_VCPU_QUOTA_CODE)
        assert change.zone == "us-east-1b" and change.quota == 96
        assert (change.old.vcpus, change.new.vcpus) == (48, 4)
        assert change.new.gpu_count == 1 and change.new.gpu_name == "NVIDIA L40S"
        assert [u.instance_id for u in change.others] == ["i-0000000000000000a"]  # not itself, not m5
        assert change.others_vcpus == 48
        text = "\n".join(cli.format_type_change(change))
        assert "g4dn.12xlarge (48 vCPU, 192 GiB, 4x NVIDIA T4 16 GiB) -> g6e.xlarge (4 vCPU, 32 GiB, 1x NVIDIA L40S 45 GiB)" in text
        assert "(quota 96): -44 when trainer-2 runs" in text
        assert "52 in use (as g4dn.12xlarge: 96)" in text
        assert "i-0000000000000000a g4dn.12xlarge running Trainer-1: 48 vCPU" in text
        assert "WARNING" not in text

    def test_warns_when_the_quota_would_be_exceeded(self, tmp_path):
        others = [("i-0000000000000000a", "g4dn.12xlarge", 24, "Trainer-1"), ("i-x", "g5.12xlarge", 24, "")]
        change = self._hosts(tmp_path, _fake_ec2(others=others)).plan_type_change("trainer-2", "g6e.xlarge")
        text = "\n".join(cli.format_type_change(change))
        assert "100 in use" in text and "WARNING: 100 vCPU exceed the quota of 96" in text
        assert "i-x g5.12xlarge running: 48 vCPU" in text

    def test_unreadable_quota_is_reported_not_fatal(self, tmp_path):
        quotas = _fake_quotas(error="AccessDeniedException")
        change = self._hosts(tmp_path, _fake_ec2(), quotas).plan_type_change("trainer-2", "g6e.xlarge")
        assert change.quota is None and "AccessDeniedException" in change.quota_error
        assert "quota not readable: " in "\n".join(cli.format_type_change(change))

    def test_expired_credentials_on_quota_are_not_swallowed(self, tmp_path):
        with pytest.raises(AwsCredentialsError):
            self._hosts(tmp_path, _fake_ec2(), _fake_quotas(error="ExpiredToken")).plan_type_change(
                "trainer-2", "g6e.xlarge")

    def test_set_type_modifies_and_confirms(self, tmp_path):
        client = _fake_ec2()
        state = self._hosts(tmp_path, client).set_type("trainer-2", "g6e.xlarge")
        client.modify_instance_attribute.assert_called_once_with(InstanceId=_T2, InstanceType={"Value": "g6e.xlarge"})
        assert state.instance_type == "g6e.xlarge" and state.state == "stopped"

    def test_set_type_waits_for_describe_to_show_the_new_type(self, tmp_path, monkeypatch):
        client = _fake_ec2()
        describe = client.describe_instances.side_effect
        stale = iter([True, True, False])

        def eventually_consistent(**kw):
            response = describe(**kw)
            if "InstanceIds" in kw and next(stale, False):
                response["Reservations"][0]["Instances"][0]["InstanceType"] = "g4dn.12xlarge"
            return response
        client.describe_instances.side_effect = eventually_consistent
        sleeps = []
        monkeypatch.setattr(ec2_manager.time, "sleep", sleeps.append)
        state = self._hosts(tmp_path, client).set_type("trainer-2", "g6e.xlarge")
        assert state.instance_type == "g6e.xlarge" and len(sleeps) == 2

    def test_set_type_gives_up_when_the_type_never_shows(self, tmp_path, monkeypatch):
        client = _fake_ec2()
        client.modify_instance_attribute.side_effect = None
        monkeypatch.setattr(ec2_manager.time, "sleep", lambda s: None)
        with pytest.raises(RuntimeError, match="still reports g4dn.12xlarge"):
            self._hosts(tmp_path, client).set_type("trainer-2", "g6e.xlarge")

    def test_aws_refusal_becomes_runtime_error(self, tmp_path):
        client = _fake_ec2()
        client.modify_instance_attribute.side_effect = _client_error("IncorrectInstanceState", "not stopped")
        with pytest.raises(RuntimeError, match="AWS refused to change trainer-2 to g6e.xlarge: IncorrectInstanceState"):
            self._hosts(tmp_path, client).set_type("trainer-2", "g6e.xlarge")

    def test_cli_changes_type(self, tmp_path, monkeypatch, capsys):
        client = _fake_ec2()
        monkeypatch.setattr(cli, "load_ec2_settings", lambda: _settings(tmp_path))
        monkeypatch.setattr(cli, "Ec2Hosts", lambda s: Ec2Hosts(s, client=client, quotas_client=_fake_quotas()))
        cli.main(["set-type", "trainer-2", "g6e.xlarge"])
        client.modify_instance_attribute.assert_called_once()
        assert "trainer-2 is now g6e.xlarge (stopped)" in capsys.readouterr().out

    def test_cli_same_type_changes_nothing(self, tmp_path, monkeypatch, capsys):
        client = _fake_ec2(state="running")
        monkeypatch.setattr(cli, "load_ec2_settings", lambda: _settings(tmp_path))
        monkeypatch.setattr(cli, "Ec2Hosts", lambda s: Ec2Hosts(s, client=client, quotas_client=_fake_quotas()))
        cli.main(["set-type", "trainer-2", "g4dn.12xlarge"])
        client.modify_instance_attribute.assert_not_called()
        assert "already g4dn.12xlarge" in capsys.readouterr().out

    def test_cli_refusal_exits_1(self, tmp_path, monkeypatch):
        client = _fake_ec2(state="running")
        monkeypatch.setattr(cli, "load_ec2_settings", lambda: _settings(tmp_path))
        monkeypatch.setattr(cli, "Ec2Hosts", lambda s: Ec2Hosts(s, client=client, quotas_client=_fake_quotas()))
        with pytest.raises(SystemExit) as exc:
            cli.main(["set-type", "trainer-2", "g6e.xlarge"])
        assert exc.value.code == 1
        client.modify_instance_attribute.assert_not_called()


# ===========================================================================
# CLI decisions: stop refusal, train command, status rendering
# ===========================================================================

def _report(runs=(), gpus=None):
    return {
        "time": time.time(), "uptime_seconds": 60, "kernel": "k",
        "gpus": gpus if gpus is not None else [
            {"index": 0, "name": "Tesla T4", "util_percent": 97, "memory_used_mib": 9000,
             "memory_total_mib": 15360, "process_pids": [1]},
            {"index": 1, "name": "Tesla T4", "util_percent": 0, "memory_used_mib": 0,
             "memory_total_mib": 15360, "process_pids": []},
        ],
        "gpu_error": None,
        "runs": list(runs),
        "disk": {"total_bytes": 10 * 1024 ** 3, "used_bytes": 4 * 1024 ** 3, "free_bytes": 6 * 1024 ** 3,
                 "dirs": {"data": 1024 ** 3}},
        "watchdog": {"timer": "active", "status": "checked=1 active= none idle_seconds=120 idle_minutes=1440 dry_run=0"},
        "ssh_sessions": 1,
    }


def _run(name, state, unfetched=False, gpu="0"):
    return {"name": name, "state": state, "gpu": gpu, "started_at": "t0", "finished_at": None,
            "exit_code": None, "epoch": "2/8", "step": "10/48", "last_lines": ["line a", "line b"],
            "commit": "abc", "command": [], "fetched_at": None, "unfetched": unfetched}


class TestStopRefusal:

    @pytest.fixture
    def setup_cli(self, tmp_path, monkeypatch):
        ec2 = MagicMock()
        ec2.describe_one.return_value = HostState("trainer-1", "i-a", "running", "10.0.0.1", None, "g4dn")
        ec2.stop.return_value = HostState("trainer-1", "i-a", "stopped", "10.0.0.1", None, "g4dn")
        monkeypatch.setattr(cli, "load_ec2_settings", lambda: _settings(tmp_path))
        monkeypatch.setattr(cli, "Ec2Hosts", lambda settings: ec2)
        return ec2

    def _args(self, force=False):
        return SimpleNamespace(host="trainer-1", force=force, no_wait=False)

    def test_refuses_with_active_run(self, setup_cli, monkeypatch):
        monkeypatch.setattr(cli, "host_report", lambda *a, **k: _report([_run("a", "running")]))
        with pytest.raises(RuntimeError, match="active runs: a"):
            cli.cmd_stop(self._args())
        setup_cli.stop.assert_not_called()

    def test_refuses_with_unfetched_results(self, setup_cli, monkeypatch):
        monkeypatch.setattr(cli, "host_report", lambda *a, **k: _report([_run("b", "finished", unfetched=True)]))
        with pytest.raises(RuntimeError, match="results not fetched: b"):
            cli.cmd_stop(self._args())
        setup_cli.stop.assert_not_called()

    def test_force_stops(self, setup_cli, monkeypatch):
        monkeypatch.setattr(cli, "host_report", lambda *a, **k: _report([_run("a", "running")]))
        cli.cmd_stop(self._args(force=True))
        setup_cli.stop.assert_called_once_with("trainer-1", wait=True)

    def test_stops_when_idle(self, setup_cli, monkeypatch):
        monkeypatch.setattr(cli, "host_report", lambda *a, **k: _report([_run("c", "finished")]))
        cli.cmd_stop(self._args())
        setup_cli.stop.assert_called_once()

    def test_unreachable_host_needs_force(self, setup_cli, monkeypatch):
        def unreachable(*a, **k):
            raise ec2_host.HostUnreachableError("no route")
        monkeypatch.setattr(cli, "host_report", unreachable)
        with pytest.raises(RuntimeError, match="--force"):
            cli.cmd_stop(self._args())
        setup_cli.stop.assert_not_called()


class TestTrainCommand:

    def test_stage1_gets_run_paths_before_user_overrides(self, tmp_path):
        cmd = cli.build_train_command(_settings(tmp_path), "r1", ec2_config.STAGE1_MODULE,
                                      ["--config", "t4", "run.character=alice"])
        assert cmd[:3] == ["/home/ubuntu/flash_lips/venv/bin/python", "-m", ec2_config.STAGE1_MODULE]
        assert cmd[3] == "run.data_root=/home/ubuntu/flash_lips/data/characters"
        assert cmd[4] == "run.output_dir=/home/ubuntu/flash_lips/runs/r1/output"
        assert cmd[5:] == ["--config", "t4", "run.character=alice"]

    def test_placeholders_for_other_modules(self, tmp_path):
        cmd = cli.build_train_command(_settings(tmp_path), "r2", "flash_lips.scripts.training.train_stage2",
                                      ["--data-root", "{data}/characters", "--output-dir", "{out}"])
        assert cmd[3:] == ["--data-root", "/home/ubuntu/flash_lips/data/characters",
                           "--output-dir", "/home/ubuntu/flash_lips/runs/r2/output"]

    def test_job_command_placeholders(self, tmp_path):
        cmd = cli.build_job_command(_settings(tmp_path), "dl", ["bash", "{code}/scripts/get.sh", "{data}/raw", "{python}"])
        assert cmd == ["bash", "/home/ubuntu/flash_lips/runs/dl/code/scripts/get.sh",
                       "/home/ubuntu/flash_lips/data/raw", "/home/ubuntu/flash_lips/venv/bin/python"]

    def test_exec_placeholders_have_no_run(self, tmp_path):
        assert cli._expand("ls {data} {out}", _settings(tmp_path), run=None) == "ls /home/ubuntu/flash_lips/data {out}"

    def test_arguments_after_double_dash_reach_train(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(cli, "cmd_train", lambda args: seen.update(vars(args)))
        cli.main(["train", "trainer-1", "--run", "x", "--gpu", "2", "--", "--config", "t4", "a=b"])
        assert seen["run"] == "x" and seen["gpu"] == "2"
        assert seen["train_args"] == ["--config", "t4", "a=b"]

    def test_double_dash_rejected_for_other_commands(self):
        with pytest.raises(SystemExit):
            cli.main(["status", "--", "x"])

    def test_several_gpus_run_stage1_under_torchrun(self, tmp_path):
        cmd = cli.build_train_command(_settings(tmp_path), "r1", ec2_config.STAGE1_MODULE,
                                      ["--config", "t4"], gpus=4)
        assert cmd[:7] == ["/home/ubuntu/flash_lips/venv/bin/python", "-m", "torch.distributed.run",
                           "--standalone", "--nproc_per_node=4", "-m", ec2_config.STAGE1_MODULE]
        assert cmd[7] == "run.data_root=/home/ubuntu/flash_lips/data/characters"
        assert cmd[8] == "run.output_dir=/home/ubuntu/flash_lips/runs/r1/output"
        assert cmd[9:] == ["--config", "t4"]

    def test_several_gpus_only_for_stage1(self, tmp_path):
        with pytest.raises(ValueError, match="only"):
            cli.build_train_command(_settings(tmp_path), "r2", "flash_lips.scripts.training.train_stage2", [], gpus=2)

    def test_gpus_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError, match="at least 1"):
            cli.build_train_command(_settings(tmp_path), "r1", ec2_config.STAGE1_MODULE, [], gpus=0)

    @pytest.mark.parametrize("gpu,gpus,expected", [
        ("auto", 1, "auto"), ("auto", 4, "auto:4"), ("2", 1, "2"), ("0,1,2,3", 4, "0,1,2,3"),
    ])
    def test_gpu_spec(self, gpu, gpus, expected):
        assert cli.gpu_spec(gpu, gpus) == expected

    @pytest.mark.parametrize("gpu,gpus", [("0,1", 4), ("0,0", 2), ("a", 1), ("1", 0), ("0,1", 1)])
    def test_gpu_spec_rejects_mismatch(self, gpu, gpus):
        with pytest.raises(ValueError):
            cli.gpu_spec(gpu, gpus)

    def test_gpus_flag_reaches_train(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(cli, "cmd_train", lambda args: seen.update(vars(args)))
        cli.main(["train", "trainer-2", "--run", "x", "--gpus", "4", "--", "--config", "t4"])
        assert seen["gpus"] == 4 and seen["gpu"] == "auto"


class TestFormatting:

    def test_host_lines(self):
        state = HostState("trainer-1", "i-a", "running", "10.0.0.1",
                          datetime.now(timezone.utc), "g4dn.12xlarge")
        text = "\n".join(cli.format_host(state, "trainer-1", _report([_run("a", "running"),
                                                                        _run("b", "failed", True, "1")]), 1))
        assert "watchdog: idle 2/1440 min" in text
        assert "gpu0 Tesla T4: 97% util, 9000/15360 MiB  [run a]" in text
        assert "gpu1 Tesla T4: 0% util, 0/15360 MiB  [free]" in text
        assert "NOT FETCHED" in text
        assert "| line b" in text and "| line a" not in text

    def test_run_on_several_gpus(self):
        state = HostState("trainer-2", "i-b", "running", "10.0.0.2",
                          datetime.now(timezone.utc), "g4dn.12xlarge")
        text = "\n".join(cli.format_host(state, "trainer-2", _report([_run("ddp", "running", gpu="0,1")]), 1))
        assert "gpu0 Tesla T4: 97% util, 9000/15360 MiB  [run ddp]" in text
        assert "gpu1 Tesla T4: 0% util, 0/15360 MiB  [run ddp]" in text
        assert "gpus 0,1" in text

    def test_host_with_one_gpu(self):
        state = HostState("trainer-2", "i-b", "running", "10.0.0.2", datetime.now(timezone.utc), "g6e.xlarge")
        gpu = {"index": 0, "name": "NVIDIA L40S", "util_percent": 98, "memory_used_mib": 30000,
               "memory_total_mib": 46068, "process_pids": [7]}
        text = "\n".join(cli.format_host(state, "trainer-2", _report([_run("p", "running")], gpus=[gpu]), 0))
        assert text.splitlines()[0].startswith("trainer-2  i-b  g6e.xlarge  running")
        assert "gpu0 NVIDIA L40S: 98% util, 30000/46068 MiB  [run p]" in text
        assert "gpu1" not in text

    def test_unfinished_business(self):
        active, unfetched = cli.unfinished_business(_report([
            _run("a", "running"), _run("b", "finished", True), _run("c", "failed")]))
        assert active == ["a"] and unfetched == ["b"]


# ===========================================================================
# Host report (runs on the host; tested here against a fake run tree)
# ===========================================================================

class TestHostReport:

    @pytest.fixture
    def hr(self):
        return _load_host_report()

    def _make_run(self, root: Path, name: str, **files: str) -> Path:
        run_dir = root / "runs" / name
        run_dir.mkdir(parents=True)
        for fname, content in files.items():
            (run_dir / fname).write_text(content, encoding="utf-8")
        return run_dir

    def test_states(self, hr, tmp_path):
        cases = {
            "fin": dict(pid="999999", exit_code="0"),
            "fail": dict(pid="999999", exit_code="1"),
            "kill": dict(pid="999999", exit_code="143", killed=""),
            "intr": dict(pid="999999"),
            "none": dict(),
        }
        for name, files in cases.items():
            self._make_run(tmp_path, name, **files)
        states = {n: hr.run_state(str(tmp_path / "runs" / n), n) for n in cases}
        assert states == {"fin": "finished", "fail": "failed", "kill": "killed",
                          "intr": "interrupted", "none": "not-started"}

    def test_progress_from_tqdm_log(self, hr, tmp_path):
        log = tmp_path / "train.log"
        log.write_text("INFO - Epoch 3/8\nEpoch 2:  10%|#  | 5/48 [00:01<00:09]\rEpoch 2:  20%|## | 10/48 [00:02<00:08]\n",
                       encoding="utf-8")
        epoch, step, lines = hr._progress(str(log), 2)
        assert epoch == "3/8" and step == "10/48"
        assert lines == ["INFO - Epoch 3/8", "Epoch 2:  20%|## | 10/48 [00:02<00:08]"]

    def test_unfetched_until_fetched(self, hr, tmp_path):
        run_dir = self._make_run(tmp_path, "r", pid="999999", exit_code="0")
        (run_dir / "output").mkdir()
        (run_dir / "output" / "visual_editor_best.pt").write_bytes(b"x")
        (run_dir / "train.log").write_text("done\n", encoding="utf-8")
        assert hr._run(str(tmp_path), "r", 0)["unfetched"] is True
        (run_dir / "fetched_at").write_text(str(time.time() + 5), encoding="utf-8")
        assert hr._run(str(tmp_path), "r", 0)["unfetched"] is False


# ===========================================================================
# Host operations over SSH (scripts sent on stdin)
# ===========================================================================

class TestHostOps:

    def test_watchdog_script_installs_units_and_conf(self):
        script = ec2_host.watchdog_install_script(17)
        assert "\r" not in script
        assert "IDLE_MINUTES=17" in script
        assert "/usr/local/sbin/flash-lips-idle-watchdog" in script
        assert f"systemctl enable --now {ec2_config.WATCHDOG_TIMER}" in script

    def test_ssh_exit_255_is_unreachable(self, monkeypatch):
        monkeypatch.setattr(ec2_host, "run_ssh", lambda *a, **k: subprocess.CompletedProcess(
            a, 255, stdout="", stderr="Connection timed out"))
        with pytest.raises(ec2_host.HostUnreachableError, match="Connection timed out"):
            _target().run("true")

    def test_remote_failure_raises(self, monkeypatch):
        monkeypatch.setattr(ec2_host, "run_ssh", lambda *a, **k: subprocess.CompletedProcess(
            a, 3, stdout="NO_FREE_GPU", stderr=""))
        with pytest.raises(RuntimeError, match="exit 3"):
            _target().run("false")

    def test_launch_reports_no_free_gpu(self, monkeypatch):
        calls = []

        def fake_ssh(host, port, user, command, **kw):
            calls.append(command)
            return subprocess.CompletedProcess(command, 3, stdout="NO_FREE_GPU: every GPU is held", stderr="")
        monkeypatch.setattr(ec2_host, "run_ssh", fake_ssh)
        with pytest.raises(RuntimeError, match="NO_FREE_GPU"):
            ec2_host.launch_run(_target(), RemoteLayout("/r"), "x", "auto", ["/r/venv/bin/python", "-m", "m"])
        assert "/r/runs/x/code/scripts/deployment/host_files/flash-lips-launch.sh" in calls[0]
        assert " /r x auto -- /r/venv/bin/python -m m" in calls[0]

    @pytest.mark.parametrize("capability,covered", [
        ((7, 5), True),    # T4
        ((8, 9), True),    # L40S runs the sm_86 kernels
        ((9, 0), True),
        ((10, 0), False),
        ((12, 0), False),  # RTX PRO 6000 Blackwell
    ])
    def test_cu126_arch_list(self, capability, covered):
        cu126 = ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
        assert ec2_host.torch_covers_capability(cu126, capability) is covered

    @pytest.mark.parametrize("arch_list,capability,covered", [
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (12, 0), True),
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (7, 5), True),
        (["sm_80", "sm_86"], (7, 5), False),
        (["sm_86", "compute_90"], (12, 0), True),   # PTX is compiled for newer GPUs
        (["sm_90a"], (9, 0), True),
        (["sm_90a"], (9, 1), False),                # arch-specific code runs on its own GPU only
        (["sm_100"], (12, 0), False),
    ])
    def test_arch_coverage(self, arch_list, capability, covered):
        assert ec2_host.torch_covers_capability(arch_list, capability) is covered

    def _torch_target(self, **info):
        reply = {"torch": "2.9.1+cu126", "cuda": "12.6", "gpus": 1, "names": ["NVIDIA L40S"],
                 "capability": [8, 9], "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90"],
                 "cudnn_tf32": True, "matmul_tf32": False}
        reply.update(info)
        target = MagicMock()
        target.run.return_value = subprocess.CompletedProcess("", 0, stdout="warning line\n" + json.dumps(reply))
        return target

    def test_check_torch_on_one_gpu(self):
        info = ec2_host.check_torch(self._torch_target(), RemoteLayout("/r"), expected_gpus=1)
        assert info["names"] == ["NVIDIA L40S"] and info["cudnn_tf32"] is True

    def test_check_torch_without_kernels_for_the_gpu(self):
        target = self._torch_target(names=["NVIDIA RTX PRO 6000 Blackwell Server Edition"], capability=[12, 0])
        with pytest.raises(RuntimeError, match="has no kernels for the NVIDIA RTX PRO 6000.*sm_120"):
            ec2_host.check_torch(target, RemoteLayout("/r"), expected_gpus=1)

    def test_check_torch_gpu_count_mismatch(self):
        with pytest.raises(RuntimeError, match="sees 1 GPUs, nvidia-smi sees 4"):
            ec2_host.check_torch(self._torch_target(), RemoteLayout("/r"), expected_gpus=4)

    def test_prepare_preprocessing_env_sends_the_script_and_runs_it_on_the_root(self):
        target = MagicMock()
        target.run.return_value = subprocess.CompletedProcess("", 0, stdout="CHECK audio ok\n")
        out = ec2_host.prepare_preprocessing_env(target, RemoteLayout("/r"))
        command = target.run.call_args.args[0]
        assert out == "CHECK audio ok\n"
        assert f"cat > /r/setup/{ec2_config.PREPROCESSING_ENV_SCRIPT}" in command
        assert command.endswith(f"/r/setup/{ec2_config.PREPROCESSING_ENV_SCRIPT} /r")
        assert target.run.call_args.kwargs["input"] == ec2_host._host_file(ec2_config.PREPROCESSING_ENV_SCRIPT)

    def test_requirements_hash_ignores_line_endings(self, tmp_path):
        for name in ec2_config.REQUIREMENTS_FILES:
            (tmp_path / name).write_bytes(b"torch==2.9.1\r\n")
        crlf = ec2_host.requirements_hash(tmp_path)
        for name in ec2_config.REQUIREMENTS_FILES:
            (tmp_path / name).write_bytes(b"torch==2.9.1\n")
        assert ec2_host.requirements_hash(tmp_path) == crlf


class TestDriver:

    def _status(self, working, version, gpus=4):
        return ec2_host.DriverStatus(working=working, version=version, gpu_count=gpus, kernel="k", detail="")

    def test_working_current_driver_is_left_alone(self, monkeypatch):
        target = MagicMock()
        monkeypatch.setattr(ec2_host, "driver_status", lambda t: self._status(True, "580.126.20"))
        monkeypatch.setattr(ec2_host, "reboot", lambda t: pytest.fail("no reboot expected"))
        before, after = ec2_host.ensure_driver(target)
        assert before.version == after.version == "580.126.20"
        target.bash.assert_not_called()

    def test_older_branch_is_upgraded_and_rebooted(self, monkeypatch):
        target = MagicMock()
        states = iter([self._status(True, "570.211.01"), self._status(True, "580.126.20")])
        monkeypatch.setattr(ec2_host, "driver_status", lambda t: next(states))
        rebooted = []
        monkeypatch.setattr(ec2_host, "reboot", lambda t: rebooted.append(t))
        before, after = ec2_host.ensure_driver(target)
        assert (before.version, after.version) == ("570.211.01", "580.126.20")
        script = target.bash.call_args.args[0]
        assert f"nvidia-headless-{ec2_config.NVIDIA_DRIVER_BRANCH}-server" in script
        assert rebooted == [target]

    def test_broken_driver_tries_repair_first(self, monkeypatch):
        target = MagicMock()
        states = iter([self._status(False, None, 0), self._status(True, "580.126.20")])
        monkeypatch.setattr(ec2_host, "driver_status", lambda t: next(states))
        monkeypatch.setattr(ec2_host, "reboot", lambda t: pytest.fail("repair was enough"))
        ec2_host.ensure_driver(target)
        assert "dkms autoinstall" in target.bash.call_args.args[0]

    def test_unrepairable_driver_raises(self, monkeypatch):
        target = MagicMock()
        monkeypatch.setattr(ec2_host, "driver_status", lambda t: self._status(False, None, 0))
        monkeypatch.setattr(ec2_host, "reboot", lambda t: None)
        with pytest.raises(RuntimeError, match="does not work after repair"):
            ec2_host.ensure_driver(target)


class TestPythonEnv:

    def test_gui_opencv_is_replaced_by_headless_after_requirements(self, tmp_path):
        for name in ec2_config.REQUIREMENTS_FILES:
            (tmp_path / name).write_text("numpy\r\n", encoding="utf-8")
        target = MagicMock()
        target.bash.return_value.stdout = "REQUIREMENTS_UNCHANGED\n"
        assert ec2_host.ensure_python_env(target, RemoteLayout("/r"), tmp_path) is False
        script = target.bash.call_args.args[0]
        # Runs on every setup (also when the requirements are unchanged), after the install.
        swap = script.index("-headless==")
        assert script.index("REQUIREMENTS_UNCHANGED") < swap
        # The contrib wheel's cv2 (a superset) is installed last.
        loop = script[script.index("for pkg in"):]
        assert loop.index("opencv-python ") < loop.index("opencv-contrib-python")
        assert script.rstrip().endswith('/r/venv/bin/python -c "import cv2"')


class TestRunSsh:

    def test_input_sent_as_utf8_bytes_and_output_decoded(self, monkeypatch):
        seen = {}

        def fake_run(cmd, **kw):
            seen.update(kw)
            return subprocess.CompletedProcess(cmd, 0, stdout=b"ok\n", stderr=b"")
        monkeypatch.setattr(ssh_client.subprocess, "run", fake_run)
        result = ssh_client.run_ssh("h", 22, "u", "bash -s", key_path="k", capture=True, input="echo a\necho b\n")
        assert seen["input"] == b"echo a\necho b\n"
        assert result.stdout == "ok\n"

    def test_check_raises(self, monkeypatch):
        monkeypatch.setattr(ssh_client.subprocess, "run",
                            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout=None, stderr=None))
        with pytest.raises(subprocess.CalledProcessError):
            ssh_client.run_ssh("h", 22, "u", "false")


# ===========================================================================
# Transfers: git snapshot, rclone
# ===========================================================================

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / ".gitignore").write_text("output/\n", encoding="utf-8")
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


class TestSnapshot:

    def test_clean_tree_is_head(self, git_repo):
        snap = ec2_transfer.snapshot_commit(git_repo, "m")
        assert snap.sha == _git(git_repo, "rev-parse", "HEAD") and not snap.dirty

    def test_working_tree_snapshot_leaves_checkout_untouched(self, git_repo):
        (git_repo / "a.py").write_text("a = 2\n", encoding="utf-8")
        (git_repo / "new.py").write_text("n = 1\n", encoding="utf-8")
        (git_repo / "output").mkdir()
        (git_repo / "output" / "big.bin").write_bytes(b"x")
        status_before = _git(git_repo, "status", "--porcelain")
        head = _git(git_repo, "rev-parse", "HEAD")

        snap = ec2_transfer.snapshot_commit(git_repo, "m")

        assert snap.dirty and snap.base == head and snap.sha != head
        files = _git(git_repo, "ls-tree", "-r", "--name-only", snap.sha).splitlines()
        assert sorted(files) == [".gitignore", "a.py", "new.py"]
        assert _git(git_repo, "show", f"{snap.sha}:a.py") == "a = 2"
        assert _git(git_repo, "status", "--porcelain") == status_before
        assert _git(git_repo, "rev-parse", "HEAD") == head
        assert ec2_transfer.snapshot_commit(git_repo, "m").sha == snap.sha  # same tree, same SHA

    def test_push_code(self, git_repo, monkeypatch):
        remote_cmds, pushes = [], []
        target = MagicMock(spec=SshTarget)
        target.user, target.ip, target.name, target.key_path, target.port = "ubuntu", "10.0.0.1", "t1", "k", 22
        target.run.side_effect = lambda cmd, **k: remote_cmds.append(cmd)
        real_run = subprocess.run

        def fake_run(cmd, **kw):
            if "push" in cmd:
                pushes.append((cmd, kw["env"]["GIT_SSH_COMMAND"]))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return real_run(cmd, **kw)
        monkeypatch.setattr(ec2_transfer.subprocess, "run", fake_run)
        monkeypatch.setattr(ec2_transfer.shutil, "which", lambda name: "C:\\Windows\\System32\\OpenSSH\\ssh.exe")

        snap = ec2_transfer.HostTransfer(target, RemoteLayout("/r")).push_code("run1", git_repo)

        cmd, ssh_cmd = pushes[0]
        assert cmd[-2:] == ["ubuntu@10.0.0.1:/r/repo.git", f"{snap.sha}:refs/flash-lips-runs/run1"]
        assert ssh_cmd.startswith('"C:/Windows/System32/OpenSSH/ssh.exe"')
        assert "BatchMode=yes" in ssh_cmd
        assert "git init --bare" in remote_cmds[0]
        assert f"archive {snap.sha} | tar -x -C /r/runs/run1/code" in remote_cmds[1]


class TestRclone:

    @pytest.fixture
    def transfer(self, monkeypatch):
        calls = []
        monkeypatch.setattr(ec2_transfer, "rclone_executable", lambda: "rclone")
        monkeypatch.setattr(ec2_transfer.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
        target = MagicMock(spec=SshTarget)
        target.ip, target.user, target.key_path, target.port, target.name = "10.0.0.1", "ubuntu", "C:/k.pem", 22, "t1"
        target.run.return_value = subprocess.CompletedProcess("", 0, stdout="1700000000\n", stderr="")
        return ec2_transfer.HostTransfer(target, RemoteLayout("/r")), calls, target

    def test_push_data(self, transfer, tmp_path):
        t, calls, _ = transfer
        dest = t.push_data(tmp_path, "characters/alice")
        cmd = calls[0]
        assert dest == "/r/data/characters/alice"
        assert cmd[:4] == ["rclone", "copy", str(tmp_path), ":sftp:/r/data/characters/alice"]
        assert "--sftp-host" in cmd and "10.0.0.1" in cmd and "--checksum" not in cmd
        t.push_data(tmp_path, "x", checksum=True)
        assert "--checksum" in calls[1]

    def test_push_single_file(self, transfer, tmp_path):
        t, calls, _ = transfer
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        t.push_data(clip, "benchmark/clip.mp4")
        assert calls[0][:4] == ["rclone", "copyto", str(clip), ":sftp:/r/data/benchmark/clip.mp4"]

    @pytest.mark.parametrize("name", ["", "/abs", "../up", "a\\b"])
    def test_push_data_rejects_names(self, transfer, tmp_path, name):
        with pytest.raises(ValueError):
            transfer[0].push_data(tmp_path, name)

    def test_fetch_filters_and_marks_fetched(self, transfer, tmp_path):
        t, calls, target = transfer
        t.fetch_results("r1", tmp_path / "out")
        cmd = calls[0]
        assert cmd[:4] == ["rclone", "copy", ":sftp:/r/runs/r1", str(tmp_path / "out")]
        filters = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--filter"]
        assert filters == ["- /code/**", "- /pkg/**", "+ *_best.pt", "+ *_best_sync.pt", "- *.pt"]
        assert target.run.call_args_list[-1].args[0] == "echo 1700000000 > /r/runs/r1/fetched_at"

    @pytest.mark.parametrize("selection,kept", [
        ("none", []), ("ema-best", ["+ *_ema_best.pt", "+ *_ema_best_sync.pt"]),
        ("ema-epochs", ["+ *_ema_best.pt", "+ *_ema_best_sync.pt", "+ *_ema_epoch*.pt"]),
        ("best-final", ["+ *_best.pt", "+ *_best_sync.pt", "+ *_final.pt"]),
        ("all", ["+ *.pt"]),
    ])
    def test_checkpoint_selections(self, selection, kept):
        f = ec2_transfer.fetch_filters(selection)
        rules = [f[i + 1] for i in range(0, len(f), 2)]
        assert rules == ["- /code/**", "- /pkg/**", *kept, "- *.pt"]

    def test_unknown_checkpoint_selection(self):
        with pytest.raises(ValueError):
            ec2_transfer.fetch_filters("latest")

    def test_failed_fetch_is_not_marked(self, transfer, tmp_path, monkeypatch):
        t, _, target = transfer
        monkeypatch.setattr(ec2_transfer.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 5))
        with pytest.raises(RuntimeError, match="rclone exited 5"):
            t.fetch_results("r1", tmp_path / "out")
        assert not any("fetched_at" in c.args[0] for c in target.run.call_args_list)


# ===========================================================================
# RunPod path (shares ssh_client and the .env loader)
# ===========================================================================

class TestRunPodPath:

    def test_remote_train_builds_stage1_command(self):
        from flash_lips.scripts.deployment import remote_train
        args = SimpleNamespace(config="rtx_4090", character="alice", train_overrides=["training.epochs=2"])
        cmd = remote_train._build_train_command(args)
        assert "-m flash_lips.scripts.training.train_stage1 --config rtx_4090" in cmd
        assert cmd.endswith("training.epochs=2")

    def test_runpod_parser_has_its_commands(self):
        from flash_lips.scripts.deployment import remote_train
        sub = remote_train.build_parser()._subparsers._group_actions[0].choices
        assert {"launch", "upload", "train", "logs", "download", "stop", "shell"} <= set(sub)


# ===========================================================================
# Synthetic smoke-test character
# ===========================================================================

class TestSyntheticCharacter:

    def test_dataset_reads_it(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
        from flash_lips.scripts.tools.make_synthetic_character import make_character
        make_character(tmp_path, "synth", frames=20)
        train = VisualEditorDataset("synth", tmp_path, split="train")
        val = VisualEditorDataset("synth", tmp_path, split="val")
        sample = train[0]
        assert len(train) == 16 and len(val) == 2
        assert tuple(sample["target"].shape) == (3, 256, 256)
        assert 0.0 < float(sample["mouth_mask"].mean()) < 0.5

    def test_refuses_to_overwrite(self, tmp_path):
        from flash_lips.scripts.tools.make_synthetic_character import make_character
        make_character(tmp_path, "synth", frames=20)
        with pytest.raises(FileExistsError):
            make_character(tmp_path, "synth", frames=20)
