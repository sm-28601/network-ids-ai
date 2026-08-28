from __future__ import annotations

import json
import platform
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkAdapter:
    name: str
    description: str
    status: str
    ip_address: str | None
    gateway: str | None

    @property
    def usable(self) -> bool:
        return self.status.lower() == "up" and bool(self.ip_address and self.gateway)


_VIRTUAL_ADAPTER_PATTERN = re.compile(
    r"virtual|vmware|virtualbox|hyper-v|hyperv|wsl|docker|loopback|tunnel|wifi direct|bluetooth",
    re.IGNORECASE,
)
_WIRELESS_PATTERN = re.compile(r"wi-?fi|wireless|wlan", re.IGNORECASE)
_ETHERNET_PATTERN = re.compile(r"ethernet|lan", re.IGNORECASE)


def _powershell_adapters() -> list[NetworkAdapter]:
    command = (
        "Get-NetIPConfiguration | "
        "Select-Object InterfaceAlias,InterfaceDescription,"
        "@{Name='Status';Expression={$_.NetAdapter.Status}},"
        "@{Name='IPAddress';Expression={($_.IPv4Address | Select-Object -First 1).IPAddress}},"
        "@{Name='Gateway';Expression={$_.IPv4DefaultGateway.NextHop}} | "
        "ConvertTo-Json -Depth 3"
    )
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            check=True,
            capture_output=True,
            text=True,
        )
        raw_adapters = json.loads(completed.stdout or "[]")
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not inspect Windows network adapters: {error}") from error

    if isinstance(raw_adapters, dict):
        raw_adapters = [raw_adapters]
    return [
        NetworkAdapter(
            name=str(item.get("InterfaceAlias") or ""),
            description=str(item.get("InterfaceDescription") or ""),
            status=str(item.get("Status") or "Unknown"),
            ip_address=item.get("IPAddress"),
            gateway=item.get("Gateway"),
        )
        for item in raw_adapters
        if item.get("InterfaceAlias")
    ]


def list_adapters() -> list[NetworkAdapter]:
    if platform.system() != "Windows":
        raise RuntimeError("Automatic interface detection is currently supported on Windows only.")
    return _powershell_adapters()


def _is_physical_candidate(adapter: NetworkAdapter) -> bool:
    identity = f"{adapter.name} {adapter.description}"
    is_supported_type = _ETHERNET_PATTERN.search(identity) or _WIRELESS_PATTERN.search(identity)
    return adapter.usable and bool(is_supported_type) and not _VIRTUAL_ADAPTER_PATTERN.search(identity)


def select_interface() -> tuple[NetworkAdapter, list[NetworkAdapter]]:
    adapters = list_adapters()
    candidates = [adapter for adapter in adapters if _is_physical_candidate(adapter)]
    candidates.sort(key=lambda adapter: 0 if _ETHERNET_PATTERN.search(adapter.name) else 1 if _WIRELESS_PATTERN.search(adapter.name) else 2)
    if not candidates:
        raise RuntimeError("No active physical Ethernet or Wi-Fi adapter with an IPv4 default gateway was found.")
    return candidates[0], adapters


def print_adapter_summary(adapters: list[NetworkAdapter], selected: NetworkAdapter | None = None) -> None:
    print("Available adapters:")
    print("-" * 30)
    for adapter in adapters:
        state = adapter.status
        if adapter.ip_address:
            state += f" + IP -> {adapter.ip_address}"
        if adapter.gateway:
            state += f" + gateway -> {adapter.gateway}"
        print(f"{adapter.name:<24} -> {state}")
    if selected:
        print(f"\nSelected interface: {selected.name}")
        print(f"IP address: {selected.ip_address}")