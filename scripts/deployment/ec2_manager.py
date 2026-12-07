"""
Start, stop, describe and change the instance type of the EC2 training hosts through boto3.

Credentials come from the AWS profile in ``AWS_PROFILE`` (written by ``aws-azure-login``).
Instances are never launched or terminated here.
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from .ec2_config import (
    GPU_QUOTA_FAMILY_PREFIXES,
    GPU_VCPU_QUOTA_CODE,
    INSTANCE_STATE_TIMEOUT,
    EC2Settings,
    host_cache_file,
)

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
_TYPE_CHANGE_POLLS = 10
_TYPE_CHANGE_POLL_SECONDS = 3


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
    availability_zone: str | None = None
    vcpus: int | None = None  # cores x threads per core, as the vCPU quota counts them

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


@dataclass(frozen=True)
class InstanceTypeInfo:
    name: str
    vcpus: int
    memory_mib: int
    gpu_count: int
    gpu_name: str  # e.g. "NVIDIA L40S"; "" without GPUs
    gpu_memory_mib: int  # per GPU

    def describe(self) -> str:
        gpus = (f", {self.gpu_count}x {self.gpu_name} {self.gpu_memory_mib / 1024:.0f} GiB"
                if self.gpu_count else ", no GPU")
        return f"{self.name} ({self.vcpus} vCPU, {self.memory_mib / 1024:.0f} GiB{gpus})"


@dataclass(frozen=True)
class QuotaUser:
    """An instance that counts against the G and VT vCPU quota."""
    instance_id: str
    instance_type: str
    state: str
    name: str
    vcpus: int


@dataclass(frozen=True)
class TypeChange:
    """What `set-type` would change, checked against the zone and the vCPU quota."""
    host: str
    zone: str
    old: InstanceTypeInfo
    new: InstanceTypeInfo
    others: list[QuotaUser]  # other G/VT instances using the quota now
    quota: float | None  # vCPUs; None when Service Quotas could not be read
    quota_error: str

    @property
    def others_vcpus(self) -> int:
        return sum(u.vcpus for u in self.others)


def _instance_vcpus(inst: dict) -> int | None:
    cpu = inst.get("CpuOptions") or {}
    if "CoreCount" in cpu and "ThreadsPerCore" in cpu:
        return cpu["CoreCount"] * cpu["ThreadsPerCore"]
    return None


def _counts_against_gpu_quota(instance_type: str) -> bool:
    return instance_type.startswith(GPU_QUOTA_FAMILY_PREFIXES)


class Ec2Hosts:
    """boto3 operations on the hosts named in EC2_TRAINERS."""

    def __init__(self, settings: EC2Settings, client=None, quotas_client=None):
        self.settings = settings
        self._session = None
        if client is None:
            client = self._boto_session().client("ec2")
        self.client = client
        self._quotas_client = quotas_client

    def _boto_session(self):
        if self._session is None:
            self._session = boto3.Session(profile_name=self.settings.profile, region_name=self.settings.region)
        return self._session

    def _call(self, method: str, client=None, **kwargs):
        try:
            return getattr(client or self.client, method)(**kwargs)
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
                    availability_zone=(inst.get("Placement") or {}).get("AvailabilityZone"),
                    vcpus=_instance_vcpus(inst),
                ))
        states.sort(key=lambda s: names.index(s.name))
        save_host_ips(states)
        return states

    def describe_one(self, host: str) -> HostState:
        return self.describe([host])[0]

    def gpu_quota_users(self) -> list[QuotaUser]:
        """The account's G and VT instances that are pending, running or stopping in the region."""
        response = self._call(
            "describe_instances",
            Filters=[{"Name": "instance-state-name", "Values": ["pending", "running", "stopping"]}],
        )
        users = []
        for reservation in response["Reservations"]:
            for inst in reservation["Instances"]:
                itype = inst.get("InstanceType", "")
                if _counts_against_gpu_quota(itype):
                    users.append(QuotaUser(
                        instance_id=inst["InstanceId"],
                        instance_type=itype,
                        state=inst["State"]["Name"],
                        name=next((t["Value"] for t in inst.get("Tags", []) if t["Key"] == "Name"), ""),
                        vcpus=_instance_vcpus(inst) or 0,
                    ))
        return users

    def _running_gpu_instances(self) -> list[str]:
        return [f"{u.instance_id} {u.instance_type} {u.state} {u.name}".rstrip() for u in self.gpu_quota_users()]

    def gpu_vcpu_quota(self) -> tuple[float | None, str]:
        """(the G and VT on-demand vCPU quota, ""), or (None, why it could not be read)."""
        try:
            if self._quotas_client is None:
                self._quotas_client = self._boto_session().client("service-quotas")
            response = self._call("get_service_quota", client=self._quotas_client,
                                  ServiceCode="ec2", QuotaCode=GPU_VCPU_QUOTA_CODE)
        except AwsCredentialsError:
            raise
        except (ClientError, BotoCoreError) as exc:
            return None, str(exc)
        return float(response["Quota"]["Value"]), ""

    def instance_types(self, names: list[str]) -> dict[str, InstanceTypeInfo]:
        response = self._call("describe_instance_types", InstanceTypes=sorted(set(names)))
        infos = {}
        for t in response["InstanceTypes"]:
            gpus = (t.get("GpuInfo") or {}).get("Gpus") or []
            first = gpus[0] if gpus else {}
            infos[t["InstanceType"]] = InstanceTypeInfo(
                name=t["InstanceType"],
                vcpus=t["VCpuInfo"]["DefaultVCpus"],
                memory_mib=t["MemoryInfo"]["SizeInMiB"],
                gpu_count=sum(g.get("Count", 0) for g in gpus),
                gpu_name=" ".join(p for p in (first.get("Manufacturer", ""), first.get("Name", "")) if p),
                gpu_memory_mib=(first.get("MemoryInfo") or {}).get("SizeInMiB", 0),
            )
        return infos

    def type_offered(self, instance_type: str, zone: str) -> bool:
        response = self._call(
            "describe_instance_type_offerings",
            LocationType="availability-zone",
            Filters=[{"Name": "location", "Values": [zone]},
                     {"Name": "instance-type", "Values": [instance_type]}],
        )
        return any(o["InstanceType"] == instance_type for o in response.get("InstanceTypeOfferings", []))

    def plan_type_change(self, host: str, instance_type: str) -> TypeChange:
        """Check that *host* is stopped and *instance_type* is offered in its zone.

        Raises RuntimeError otherwise. Reads the vCPU quota and its other users, so the
        caller can show what the host will use when it runs.
        """
        state = self.describe_one(host)
        if state.state != "stopped":
            raise RuntimeError(
                f"{host} is {state.state}: its instance type can only be changed while it is stopped. "
                f"Stop it first (python -m scripts.deployment.ec2 stop {host})."
            )
        zone = state.availability_zone
        if not zone:
            raise RuntimeError(f"{host}: EC2 reported no availability zone")
        if not self.type_offered(instance_type, zone):
            raise RuntimeError(
                f"{instance_type} is not offered in {zone}, {host}'s availability zone "
                f"(or is not an instance type). {host} stays {state.instance_type}."
            )
        infos = self.instance_types([state.instance_type, instance_type])
        quota, quota_error = self.gpu_vcpu_quota()
        others = [u for u in self.gpu_quota_users() if u.instance_id != state.instance_id]
        return TypeChange(host=host, zone=zone, old=infos[state.instance_type], new=infos[instance_type],
                          others=others, quota=quota, quota_error=quota_error)

    def set_type(self, host: str, instance_type: str) -> HostState:
        """Change a stopped host's instance type (disk, IP and data stay); return its new state."""
        instance_id = self.settings.instance_id(host)
        try:
            self.client.modify_instance_attribute(InstanceId=instance_id, InstanceType={"Value": instance_type})
        except ClientError as exc:
            translated = _translate(exc, self.settings)
            if translated is not exc:
                raise translated from exc
            error = exc.response.get("Error", {})
            raise RuntimeError(
                f"AWS refused to change {host} to {instance_type}: {error.get('Code')}: {error.get('Message')}"
            ) from exc
        except BotoCoreError as exc:
            raise _translate(exc, self.settings) from exc
        # describe_instances is eventually consistent: the new type can take a few seconds to show.
        for _ in range(_TYPE_CHANGE_POLLS):
            state = self.describe_one(host)
            if state.instance_type == instance_type:
                return state
            time.sleep(_TYPE_CHANGE_POLL_SECONDS)
        raise RuntimeError(
            f"{host} still reports {state.instance_type} {_TYPE_CHANGE_POLLS * _TYPE_CHANGE_POLL_SECONDS} s "
            f"after the change to {instance_type}"
        )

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
            translated = _translate(exc, self.settings)
            if translated is not exc:
                raise translated from exc
            message = exc.response.get("Error", {}).get("Message", "")
            hint = (" AWS has no free capacity for this instance type in the host's zone right now: "
                    "retry later, or change the type with set-type." if code == "InsufficientInstanceCapacity" else "")
            raise RuntimeError(f"Cannot start {host}: {code}: {message.rstrip('.')}.{hint}") from exc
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
