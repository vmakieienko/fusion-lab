#!/usr/bin/env python3
"""Hourly price of a Google Cloud GPU machine type in every zone that offers it.

The Compute API lists where a machine type exists but not what it costs; prices come from the
Cloud Billing Catalog API as SKUs per region. An a3-highgpu-1g is billed as its parts: the H100,
the vCPUs and the RAM, each with an on-demand and a Spot SKU. This script adds them up.

Usage (standalone: Python standard library only, no uv needed):
    scripts/remote/gcp_prices.py                                 # a3-highgpu-1g, European zones, USD
    scripts/remote/gcp_prices.py --regions '' --currency CHF     # all regions, in CHF
    scripts/remote/gcp_prices.py --zones                         # zones only, cheapest Spot first
    scripts/remote/gcp_prices.py --show-skus                     # the SKUs that were matched

Needs gcloud logged in (`gcloud auth login`) with a default project (`gcloud config set
project <id>`). If the Cloud Billing API is not enabled in that project, the script enables it
(free; the same as `gcloud services enable cloudbilling.googleapis.com`).
List prices only: discounts, credits and taxes are not applied. Spot prices change over time.
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

COMPUTE_SERVICE = "services/6F81-5844-456A"  # Compute Engine in the Billing Catalog

# machine type -> (machine family as named in SKUs, GPU as named in SKUs)
FAMILIES = {
    "a3-highgpu": ("A3", "H100 80GB"),
    "a3-megagpu": ("A3", "H100 80GB Mega"),
    "a2-highgpu": ("A2", "A100 40GB"),
    "a2-ultragpu": ("A2", "A100 80GB"),
    "g2-standard": ("G2", "L4"),
}


def gcloud(*args: str) -> str:
    try:
        return subprocess.run(["gcloud", *args], capture_output=True, text=True, check=True).stdout.strip()
    except FileNotFoundError:
        sys.exit("gcloud not found")
    except subprocess.CalledProcessError as e:
        sys.exit(f"gcloud {' '.join(args)} failed:\n{e.stderr.strip()}")


def fetch_skus(token: str, project: str, currency: str) -> list[dict]:
    for attempt in range(7):
        try:
            return _fetch_skus(token, project, currency)
        except PermissionError as e:
            if attempt == 0:
                print(f"Cloud Billing API is not enabled in project {project}; enabling it", file=sys.stderr)
                gcloud("services", "enable", "cloudbilling.googleapis.com")
            elif attempt == 6:
                sys.exit(f"Billing Catalog API still refuses after enabling it: {e}")
            time.sleep(10)  # enabling takes a moment to propagate
    raise AssertionError


def _fetch_skus(token: str, project: str, currency: str) -> list[dict]:
    skus, page = [], ""
    while True:
        q = urllib.parse.urlencode({"currencyCode": currency, "pageSize": 5000, "pageToken": page})
        req = urllib.request.Request(f"https://cloudbilling.googleapis.com/v1/{COMPUTE_SERVICE}/skus?{q}",
                                     headers={"Authorization": f"Bearer {token}", "x-goog-user-project": project})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 403 and ("SERVICE_DISABLED" in body or "has not been used" in body):
                raise PermissionError(body[:300]) from None
            sys.exit(f"Billing Catalog API: HTTP {e.code}: {body[:400]}")
        skus += data.get("skus", [])
        page = data.get("nextPageToken", "")
        if not page:
            return skus


def unit_price(sku: dict) -> float:
    rate = sku["pricingInfo"][0]["pricingExpression"]["tieredRates"][-1]["unitPrice"]
    return int(rate.get("units", 0) or 0) + rate.get("nanos", 0) / 1e9


def classify(sku: dict, family: str, gpu: str) -> tuple[str, str] | None:
    """(part, model) for a matching SKU: part in gpu/core/ram, model in spot/ondemand."""
    usage = sku["category"]["usageType"]
    model = {"OnDemand": "ondemand", "Preemptible": "spot"}.get(usage)
    if model is None:
        return None
    d = sku["description"]
    if re.search(rf"\b{re.escape(gpu)} GPU\b", d) and "Mega" not in d.replace(gpu, ""):
        part = "gpu"
    elif re.search(rf"\b{family} Instance Core\b", d):
        part = "core"
    elif re.search(rf"\b{family} Instance Ram\b", d):
        part = "ram"
    else:
        return None
    if any(w in d for w in ("Commitment", "Reserved", "DWS", "Calendar", "Flex")):
        return None
    return part, model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine-type", default="a3-highgpu-1g")
    ap.add_argument("--regions", default="europe-",
                    help="region prefix filter, e.g. 'europe-west4'; '' for all regions (default: europe-)")
    ap.add_argument("--currency", default="USD")
    ap.add_argument("--zones", action="store_true", help="print only zone names, cheapest Spot first")
    ap.add_argument("--show-skus", action="store_true")
    args = ap.parse_args()

    prefix = args.machine_type.rsplit("-", 1)[0]
    if prefix not in FAMILIES:
        sys.exit(f"unknown machine family {prefix!r}; known: {', '.join(FAMILIES)}")
    family, gpu = FAMILIES[prefix]

    project = gcloud("config", "get-value", "project")
    if not project:
        sys.exit("no default project: gcloud config set project <id>")
    try:
        token = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True,
                               check=True).stdout.strip()
    except subprocess.CalledProcessError:
        sys.exit("gcloud is not logged in: gcloud auth login")

    flt = f"name={args.machine_type}" + (f" AND zone~^{args.regions}" if args.regions else "")
    zones = gcloud("compute", "machine-types", "list", f"--filter={flt}", "--format=value(zone)").split()
    if not zones:
        sys.exit(f"{args.machine_type} is not offered in any zone matching {args.regions!r}")
    shape = json.loads(gcloud("compute", "machine-types", "describe", args.machine_type,
                              f"--zone={zones[0]}", "--format=json"))
    vcpus, ram_gib = shape["guestCpus"], shape["memoryMb"] / 1024
    n_gpu = sum(a["guestAcceleratorCount"] for a in shape.get("accelerators", [])) or 1

    # price[(region, part, model)] = USD per hour (per GPU / vCPU / GiB)
    price, matched = {}, []
    for sku in fetch_skus(token, project, args.currency):
        c = classify(sku, family, gpu)
        if c is None:
            continue
        for region in sku.get("serviceRegions", []):
            key = (region, *c)
            price.setdefault(key, unit_price(sku))
        matched.append(sku)

    rows = []
    for z in zones:
        r = z.rsplit("-", 1)[0]
        tot = {}
        for m in ("spot", "ondemand"):
            parts = [price.get((r, p, m)) for p in ("gpu", "core", "ram")]
            tot[m] = None if None in parts else (parts[0] * n_gpu + parts[1] * vcpus + parts[2] * ram_gib,
                                                 parts[0])
        rows.append((z, tot))
    rows.sort(key=lambda x: (x[1]["spot"] is None, x[1]["spot"][0] if x[1]["spot"] else 0))

    if args.zones:
        print("\n".join(z for z, t in rows if t["spot"]))
        return

    if args.show_skus:
        for s in sorted(matched, key=lambda s: s["description"]):
            print(f"{unit_price(s):10.4f} {s['pricingInfo'][0]['pricingExpression']['usageUnit']:<8} "
                  f"{s['description']}  [{', '.join(s.get('serviceRegions', [])[:4])}]")
        print()

    cur = args.currency
    print(f"{args.machine_type}: {n_gpu}x {gpu}, {vcpus} vCPU, {ram_gib:.0f} GiB RAM; list prices in {cur}/hour")
    print(f"{'zone':<22}{'Spot total':>12}{'Spot GPU':>11}{'on-demand total':>17}{'on-demand GPU':>15}")
    fmt = lambda v: f"{v:.2f}" if v is not None else "-"
    for z, t in rows:
        s, o = t["spot"] or (None, None), t["ondemand"] or (None, None)
        print(f"{z:<22}{fmt(s[0]):>12}{fmt(s[1]):>11}{fmt(o[0]):>17}{fmt(o[1]):>15}")
    print("\nOn-demand may not be bookable for this machine type even where a price is listed "
          "(a3-highgpu-1g: Spot or Flex-start only). Boot disk and network are extra.")


if __name__ == "__main__":
    main()
