"""Monthly cost of the Fidel VM on Azure, from the public Azure Retail Prices API.

    uv run poe azure-prices
    uv run python scripts/azure_prices.py --regions westeurope southafricanorth

For each candidate VM size and region: the Linux pay-as-you-go hourly price, a 32 GiB Standard
SSD (E4 LRS) OS disk and a Standard static public IPv4, totalled for a month of 730 hours (the
hours-per-month figure Azure's pricing calculator uses). Writes results/azure_prices.json and
results/azure_prices.md. List prices in USD, no discounts, no taxes; Azure for Students pays
them from its credit.

Source: https://prices.azure.com/api/retail/prices (no key needed). VM specs come from the
Microsoft Learn size pages linked in SIZES.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from fidel.eval.results import RESULTS_DIR, git_commit

API = "https://prices.azure.com/api/retail/prices"
HOURS_PER_MONTH = 730
DEFAULT_REGIONS = ("southafricanorth", "uaenorth", "westeurope", "northeurope", "eastus")

# vCPU, memory and CPU from Microsoft Learn (pages updated 2026-07-27 and 2026-09-27, read
# 2026-12-23). All x86-64.
SIZES = {
    "Standard_B2als_v2": {
        "vcpu": 2,
        "memory_gib": 4,
        "cpu": "AMD EPYC 7763v",
        "baseline_cpu_pct": 30,
        "source": "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/basv2-series",
    },
    "Standard_B2ls_v2": {
        "vcpu": 2,
        "memory_gib": 4,
        "cpu": "Intel Xeon (Ice Lake or newer)",
        "baseline_cpu_pct": 30,
        "source": "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/bsv2-series",
    },
    "Standard_B2s": {
        "vcpu": 2,
        "memory_gib": 4,
        "cpu": "B-series v1 (end of life, retirement announced)",
        "baseline_cpu_pct": 20,
        "source": "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/bv1-series",
    },
    "Standard_B2as_v2": {
        "vcpu": 2,
        "memory_gib": 8,
        "cpu": "AMD EPYC 7763v",
        "baseline_cpu_pct": 40,
        "source": "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/basv2-series",
    },
}
DISK = {"productName": "Standard SSD Managed Disks", "meterName": "E4 LRS Disk"}
IP = {"productName": "IP Addresses", "meterName": "Standard IPv4 Static Public IP"}


def fetch(filter_: str, get=None) -> list[dict]:
    """Every item for an OData filter, following NextPageLink."""
    if get is None:
        import httpx

        def get(url, params):
            for attempt in range(4):
                try:
                    reply = httpx.get(url, params=params, timeout=90)
                    reply.raise_for_status()
                    return reply.json()
                except httpx.HTTPError:
                    if attempt == 3:
                        raise
            raise AssertionError("unreachable")

    items, url, params = [], API, {"$filter": filter_}
    while url:
        page = get(url, params)
        items += page.get("Items", [])
        url, params = page.get("NextPageLink"), None
    return items


def linux_on_demand(items: list[dict]) -> dict | None:
    """The Linux pay-as-you-go VM meter: not Windows, not Cloud Services, not Spot/Low Priority."""
    for it in items:
        if (
            it.get("type") == "Consumption"
            and it["productName"].startswith("Virtual Machines")
            and "Windows" not in it["productName"]
            and "Spot" not in it["skuName"]
            and "Low Priority" not in it["skuName"]
            and it["unitOfMeasure"] == "1 Hour"
        ):
            return it
    return None


def meter(items: list[dict], spec: dict) -> dict | None:
    return next(
        (it for it in items if all(it.get(k) == v for k, v in spec.items())),
        None,
    )


def monthly(vm_hourly: float, disk_monthly: float, ip_hourly: float) -> dict:
    vm = vm_hourly * HOURS_PER_MONTH
    ip = ip_hourly * HOURS_PER_MONTH
    total = vm + disk_monthly + ip
    return {
        "vm": vm,
        "disk": disk_monthly,
        "public_ip": ip,
        "total": total,
        "deallocated": disk_monthly + ip,  # compute stops; disk and IP keep billing
        "months_per_100_usd": 100 / total,
    }


def region_rows(region: str, sizes: list[str], get=None) -> list[dict]:
    base = f"armRegionName eq '{region}' and priceType eq 'Consumption'"
    disk = meter(
        fetch(
            f"serviceName eq 'Storage' and productName eq '{DISK['productName']}' and {base}", get
        ),
        DISK,
    )
    ip = meter(
        fetch(
            f"serviceName eq 'Virtual Network' and productName eq '{IP['productName']}' and {base}",
            get,
        ),
        IP,
    )
    rows = []
    for size in sizes:
        vm = linux_on_demand(
            fetch(f"serviceName eq 'Virtual Machines' and armSkuName eq '{size}' and {base}", get)
        )
        row = {"region": region, "size": size, **SIZES.get(size, {})}
        if vm and disk and ip:
            row["hourly_usd"] = {
                "vm": vm["retailPrice"],
                "public_ip": ip["retailPrice"],
            }
            row["disk_monthly_usd"] = disk["retailPrice"]
            row["monthly_usd"] = monthly(vm["retailPrice"], disk["retailPrice"], ip["retailPrice"])
            row["meters"] = [vm["meterId"], disk["meterId"], ip["meterId"]]
        else:
            row["missing"] = [n for n, m in (("vm", vm), ("disk", disk), ("ip", ip)) if not m]
        rows.append(row)
    return rows


def render(result: dict) -> str:
    lines = [
        "# Azure VM cost for Fidel",
        "",
        "Generated by `scripts/azure_prices.py` from `results/azure_prices.json`. "
        "Do not edit by hand.",
        "",
        f"Source: {API} (Azure Retail Prices API), queried {result['queried']} (UTC). Linux "
        f"pay-as-you-go list prices in USD, {HOURS_PER_MONTH} hours a month, no taxes. Each "
        "row adds a 32 GiB Standard SSD OS disk (E4 LRS) and a Standard static public IPv4. "
        "Deallocated = the VM is stopped and deallocated: compute is not billed, the disk and "
        "the IP still are. Months per $100 = how long the Azure for Students credit lasts.",
        "",
        "| Region | Size | vCPU | RAM GiB | VM $/h | VM $/month | Disk + IP $/month | "
        "Total $/month | Deallocated $/month | Months per $100 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        if "monthly_usd" not in r:
            lines.append(
                f"| {r['region']} | {r['size']} | {r.get('vcpu', '?')} | "
                f"{r.get('memory_gib', '?')} | not offered ({', '.join(r['missing'])}) "
                "| | | | | |"
            )
            continue
        m = r["monthly_usd"]
        lines.append(
            f"| {r['region']} | {r['size']} | {r['vcpu']} | {r['memory_gib']} | "
            f"{r['hourly_usd']['vm']:.4f} | {m['vm']:.2f} | {m['disk'] + m['public_ip']:.2f} | "
            f"**{m['total']:.2f}** | {m['deallocated']:.2f} | {m['months_per_100_usd']:.1f} |"
        )
    lines += ["", "Sizes (Microsoft Learn):", ""]
    for size, spec in SIZES.items():
        lines.append(
            f"- {size}: {spec['vcpu']} vCPU, {spec['memory_gib']} GiB, {spec['cpu']}, baseline "
            f"{spec['baseline_cpu_pct']}% CPU ([source]({spec['source']}))"
        )
    lines += ["", f"Created at commit {result['commit']}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", nargs="+", default=list(DEFAULT_REGIONS))
    parser.add_argument("--sizes", nargs="+", default=list(SIZES))
    args = parser.parse_args()
    rows = []
    for region in args.regions:
        print(f"querying {region} ...", file=sys.stderr, flush=True)
        rows += region_rows(region, args.sizes)
    result = {
        "queried": datetime.now(UTC).strftime("%Y-%m-%d"),
        "commit": git_commit(),
        "source": API,
        "hours_per_month": HOURS_PER_MONTH,
        "rows": rows,
    }
    (RESULTS_DIR / "azure_prices.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (RESULTS_DIR / "azure_prices.md").write_text(render(result), encoding="utf-8", newline="\n")
    print("wrote results/azure_prices.json and results/azure_prices.md", file=sys.stderr)


if __name__ == "__main__":
    main()
