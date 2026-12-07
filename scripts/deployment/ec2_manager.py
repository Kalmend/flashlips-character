"""
Start, stop and describe the EC2 training hosts through boto3.

Credentials come from the AWS profile in ``AWS_PROFILE`` (written by ``aws-azure-login``).
Only start, stop and describe are used: instances are never launched or terminated here.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from .ec2_config import INSTANCE_STATE_TIMEOUT, EC2Settings, host_cache_file

logger = logging.getLogger(__name__)

_CREDENTIAL_ERROR_CODES = {
    "ExpiredToken",
    "ExpiredTokenException",
    "RequestExpired",
    "InvalidClientTokenId",
    "UnrecognizedClientException",
    "AuthFailure",
}
_WAITER_DELAY = 10


class AwsCredentialsError(RuntimeError):
    """The AWS session is missing or expired."""


@dataclass(frozen=True)
class HostState:
    name: str
    instance_id: str
    state: str  # pending | running | stopping | stopped | shutting-down | terminated
    private_ip: str | None
    launch_time: datetime | None
    instance_type: str

    @property
    def uptime_minutes(self) -> int | None:
        if self.state != "running" or self.launch_time is None:
            return None
        return int((datetime.now(timezone.utc) - self.launch_time).total_seconds() // 60)


def _credentials_hint(settings: EC2Settings) -> str:
    return (
        f"AWS credentials for profile '{settings.profile}' are missing or expired. "
        "Run `aws-azure-login` (sessions last one hour) and retry. "
        "SSH commands (train, monitor, logs, fetch) keep working without AWS credentials; "
        "the hosts' idle watchdog stops them without credentials too."
    )


def _translate(exc: Exception, settings: EC2Settings) -> Exception:
    if isinstance(exc, NoCredentialsError):
        return AwsCredentialsError(_credentials_hint(settings))
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _CREDENTIAL_ERROR_CODES:
            return AwsCredentialsError(_credentials_hint(settings))
    if isinstance(exc, BotoCoreError) and "token" in str(exc).lower():
        return AwsCredentialsError(_credentials_hint(settings))
    return exc


def save_host_ips(states: list[HostState], cache_file: Path | None = None) -> None:
    """Remember each host's private IP (it is fixed for the instance's lifetime)."""
    cache_file = cache_file or host_cache_file()
    cached = load_host_ips(cache_file)
    for s in states:
        if s.private_ip:
            cached[s.name] = s.private_ip
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cached, indent=2, sort_keys=True), encoding="utf-8")


def load_host_ips(cache_file: Path | None = None) -> dict[str, str]:
    cache_file = cache_file or host_cache_file()
    if not cache_file.exists():
        return {}
    return json.loads(cache_file.read_text(encoding="utf-8"))


class Ec2Hosts:
    """boto3 operations on the hosts named in EC2_TRAINERS."""

    def __init__(self, settings: EC2Settings, client=None):
        self.settings = settings
        if client is None:
            session = boto3.Session(profile_name=settings.profile, region_name=settings.region)
            client = session.client("ec2")
        self.client = client

    def _call(self, method: str, **kwargs):
        try:
            return getattr(self.client, method)(**kwargs)
        except (ClientError, BotoCoreError) as exc:
            raise _translate(exc, self.settings) from exc

    def describe(self, hosts: list[str] | None = None) -> list[HostState]:
        names = hosts or sorted(self.settings.trainers)
        ids = {self.settings.instance_id(h): h for h in names}
        response = self._call("describe_instances", InstanceIds=list(ids))
        states = []
        for reservation in response["Reservations"]:
            for inst in reservation["Instances"]:
                states.append(HostState(
                    name=ids[inst["InstanceId"]],
                    instance_id=inst["InstanceId"],
                    state=inst["State"]["Name"],
                    private_ip=inst.get("PrivateIpAddress"),
                    launch_time=inst.get("LaunchTime"),
                    instance_type=inst.get("InstanceType", "?"),
                ))
        states.sort(key=lambda s: names.index(s.name))
        save_host_ips(states)
        return states

    def describe_one(self, host: str) -> HostState:
        return self.describe([host])[0]

    def _running_gpu_instances(self) -> list[str]:
        response = self._call(
            "describe_instances",
            Filters=[{"Name": "instance-state-name", "Values": ["pending", "running", "stopping"]}],
        )
        lines = []
        for reservation in response["Reservations"]:
            for inst in reservation["Instances"]:
                itype = inst.get("InstanceType", "")
                if itype[:1] in ("g", "v"):
                    name = next((t["Value"] for t in inst.get("Tags", []) if t["Key"] == "Name"), "")
                    lines.append(f"{inst['InstanceId']} {itype} {inst['State']['Name']} {name}".rstrip())
        return lines

    def start(self, host: str) -> HostState:
        """Start the instance and wait until EC2 reports it running."""
        instance_id = self.settings.instance_id(host)
        try:
            self.client.start_instances(InstanceIds=[instance_id])
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "VcpuLimitExceeded":
                running = "\n  ".join(self._running_gpu_instances()) or "(none listed)"
                raise RuntimeError(
                    f"Cannot start {host}: the account's vCPU quota for G instances is used up.\n"
                    f"AWS says: {exc.response['Error'].get('Message', '')}\n"
                    f"G/VT instances using the quota now:\n  {running}\n"
                    "Stop one of them (only if it is ours), or ask the owner to raise the quota "
                    "'Running On-Demand G and VT instances' in Service Quotas."
                ) from exc
            raise _translate(exc, self.settings) from exc
        except BotoCoreError as exc:
            raise _translate(exc, self.settings) from exc
        self._wait("instance_running", instance_id)
        return self.describe_one(host)

    def stop(self, host: str, wait: bool = True) -> HostState:
        """Stop the instance (its EBS disk is kept); optionally wait until it is stopped."""
        instance_id = self.settings.instance_id(host)
        self._call("stop_instances", InstanceIds=[instance_id])
        if wait:
            self._wait("instance_stopped", instance_id)
        return self.describe_one(host)

    def wait_until_stopped(self, host: str) -> None:
        self._wait("instance_stopped", self.settings.instance_id(host))

    def _wait(self, waiter_name: str, instance_id: str) -> None:
        waiter = self.client.get_waiter(waiter_name)
        try:
            waiter.wait(
                InstanceIds=[instance_id],
                WaiterConfig={"Delay": _WAITER_DELAY, "MaxAttempts": INSTANCE_STATE_TIMEOUT // _WAITER_DELAY},
            )
        except (ClientError, BotoCoreError) as exc:
            raise _translate(exc, self.settings) from exc
