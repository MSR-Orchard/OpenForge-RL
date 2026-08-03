#!/usr/bin/env python3
"""Calculate actual VM usage vs provisioned VMs in AKS clusters.

Usage:
    # Use default .azure-config (dev cluster)
    python examples/vm_usage.py

    # Use production config
    python examples/vm_usage.py --config .azure-config-production

    # Show per-node pod details
    python examples/vm_usage.py --verbose

    # Only show a specific nodepool
    python examples/vm_usage.py --nodepool sbx
"""

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PodInfo:
    namespace: str
    name: str
    node: str
    cpu_request: float  # in millicores
    mem_request: float  # in MiB
    gpu_request: int = 0


@dataclass
class NodeInfo:
    name: str
    allocatable_cpu: float  # in millicores
    allocatable_mem: float  # in MiB
    allocatable_gpu: int = 0
    nodepool: str = ""
    pods: list = field(default_factory=list)


@dataclass
class NodepoolInfo:
    name: str
    vm_size: str
    count: int
    min_count: int
    max_count: int
    autoscaling: bool


def run_cmd(cmd: list[str], check=True) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, check=check)
    return result.stdout.strip()


def parse_cpu(value: str) -> float:
    """Parse CPU value to millicores."""
    if not value or value == "<none>":
        return 0
    if value.endswith("m"):
        return float(value[:-1])
    return float(value) * 1000


def parse_memory(value: str) -> float:
    """Parse memory value to MiB."""
    if not value or value == "<none>":
        return 0
    value = value.strip()
    units = {"Ki": 1 / 1024, "Mi": 1, "Gi": 1024, "Ti": 1024 * 1024,
             "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}
    for suffix, multiplier in units.items():
        if value.endswith(suffix):
            return float(value[:-len(suffix)]) * multiplier
    # Plain bytes
    return float(value) / (1024 * 1024)


def load_config(config_path: str) -> dict:
    """Source a shell config file and return the exported variables."""
    env = {}
    with open(config_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" in line:
                key, val = line.split("=", 1)
                env[key.strip()] = val.strip().strip('"').strip("'")
    return env


def get_autoscaler_profile(resource_group: str, cluster_name: str) -> dict:
    """Get cluster autoscaler profile settings."""
    raw = run_cmd([
        "az", "aks", "show",
        "--resource-group", resource_group,
        "--name", cluster_name,
        "--query", "autoScalerProfile",
        "--output", "json",
    ])
    return json.loads(raw) if raw else {}


def get_nodepool_info(resource_group: str, cluster_name: str) -> list[NodepoolInfo]:
    """Get nodepool configurations from AKS."""
    raw = run_cmd([
        "az", "aks", "nodepool", "list",
        "--resource-group", resource_group,
        "--cluster-name", cluster_name,
        "--output", "json",
    ])
    pools = json.loads(raw)
    result = []
    for p in pools:
        result.append(NodepoolInfo(
            name=p["name"],
            vm_size=p.get("vmSize", "unknown"),
            count=p.get("count", 0),
            min_count=p.get("minCount") or 0,
            max_count=p.get("maxCount") or 0,
            autoscaling=p.get("enableAutoScaling", False),
        ))
    return result


def get_nodes() -> list[NodeInfo]:
    """Get node info from kubectl."""
    raw = run_cmd([
        "kubectl", "get", "nodes", "-o", "json",
    ])
    data = json.loads(raw)
    nodes = []
    for item in data.get("items", []):
        meta = item["metadata"]
        labels = meta.get("labels", {})
        alloc = item.get("status", {}).get("allocatable", {})

        nodepool = labels.get("agentpool", labels.get("kubernetes.azure.com/agentpool", "unknown"))
        gpu = 0
        for key in ["nvidia.com/gpu", "amd.com/gpu"]:
            if key in alloc:
                gpu = int(alloc[key])

        nodes.append(NodeInfo(
            name=meta["name"],
            allocatable_cpu=parse_cpu(alloc.get("cpu", "0")),
            allocatable_mem=parse_memory(alloc.get("memory", "0")),
            allocatable_gpu=gpu,
            nodepool=nodepool,
        ))
    return nodes


def get_pods() -> list[PodInfo]:
    """Get all non-terminated pod resource requests."""
    raw = run_cmd([
        "kubectl", "get", "pods", "-A", "-o", "json",
        "--field-selector=status.phase!=Succeeded,status.phase!=Failed",
    ])
    data = json.loads(raw)
    pods = []
    for item in data.get("items", []):
        meta = item["metadata"]
        spec = item["spec"]
        node = spec.get("nodeName", "")
        if not node:
            continue  # pending / unscheduled

        total_cpu = 0
        total_mem = 0
        total_gpu = 0
        for container in spec.get("containers", []):
            requests = container.get("resources", {}).get("requests", {})
            total_cpu += parse_cpu(requests.get("cpu", "0"))
            total_mem += parse_memory(requests.get("memory", "0"))
            for key in ["nvidia.com/gpu", "amd.com/gpu"]:
                total_gpu += int(requests.get(key, 0))
        # Also count init containers that might have higher requests
        for container in spec.get("initContainers", []):
            requests = container.get("resources", {}).get("requests", {})
            # Init containers run sequentially, but their requests reserve capacity
            # We don't add them because k8s takes max(sum(containers), max(initContainers))

        pods.append(PodInfo(
            namespace=meta.get("namespace", ""),
            name=meta.get("name", ""),
            node=node,
            cpu_request=total_cpu,
            mem_request=total_mem,
            gpu_request=total_gpu,
        ))
    return pods


def print_autoscaler_profile(profile: dict):
    """Print relevant cluster autoscaler settings."""
    if not profile:
        print("\n  (Could not retrieve autoscaler profile)")
        return

    key_settings = [
        ("scale-down-unneeded-time", "scaleDownUnneededTime",
         "How long a node must be unneeded before removal"),
        ("scale-down-delay-after-add", "scaleDownDelayAfterAdd",
         "Cooldown after adding a node before scale-down is considered"),
        ("scale-down-delay-after-delete", "scaleDownDelayAfterDelete",
         "Cooldown after deleting a node before another scale-down"),
        ("scale-down-utilization-threshold", "scaleDownUtilizationThreshold",
         "Node utilization below this triggers scale-down candidate"),
        ("max-graceful-termination-sec", "maxGracefulTerminationSec",
         "Max seconds to wait for pod termination during scale-down"),
        ("scan-interval", "scanInterval",
         "How often the autoscaler re-evaluates the cluster"),
    ]

    print(f"\n{'='*70}")
    print(f"  Cluster Autoscaler Profile")
    print(f"{'='*70}")
    for az_name, json_key, description in key_settings:
        value = profile.get(json_key, profile.get(az_name, "n/a"))
        print(f"  {az_name}: {value}")
        print(f"    ({description})")
    print()


def compute_usage(nodes: list[NodeInfo], pods: list[PodInfo], nodepools: list[NodepoolInfo],
                  autoscaler_profile: dict,
                  target_pool: str | None = None, verbose: bool = False):
    """Compute and print VM usage analysis."""
    # Map pods to nodes
    node_map = {n.name: n for n in nodes}
    for pod in pods:
        if pod.node in node_map:
            node_map[pod.node].pods.append(pod)

    # Build nodepool lookup
    pool_lookup = {p.name: p for p in nodepools}

    # Group nodes by nodepool
    pools: dict[str, list[NodeInfo]] = {}
    for node in nodes:
        pools.setdefault(node.nodepool, []).append(node)

    system_namespaces = {
        "kube-system", "calico-system", "tigera-operator",
        "gatekeeper-system", "kube-node-lease", "kube-public",
    }

    for pool_name in sorted(pools.keys()):
        if target_pool and pool_name != target_pool:
            continue

        pool_nodes = pools[pool_name]
        pool_cfg = pool_lookup.get(pool_name)

        # ── Nodepool header ──
        print(f"\n{'='*70}")
        print(f"  Nodepool: {pool_name}")
        if pool_cfg:
            print(f"  VM Size: {pool_cfg.vm_size}")
            print(f"  Autoscaling: {'ON' if pool_cfg.autoscaling else 'OFF'}"
                  f"  (min={pool_cfg.min_count}, max={pool_cfg.max_count})")
            print(f"  Provisioned VMs (count): {pool_cfg.count}")
        print(f"{'='*70}")

        # ── Collect per-VM stats ──
        vms_active = 0
        vms_idle = 0
        total_cpu_alloc = 0.0
        total_mem_alloc = 0.0
        total_gpu_alloc = 0
        # Only user-pod resource requests (what actually matters for "VMs needed")
        user_cpu_req = 0.0
        user_mem_req = 0.0
        user_gpu_req = 0
        total_user_pods = 0

        for node in sorted(pool_nodes, key=lambda n: n.name):
            total_cpu_alloc += node.allocatable_cpu
            total_mem_alloc += node.allocatable_mem
            total_gpu_alloc += node.allocatable_gpu

            user_pods = [p for p in node.pods if p.namespace not in system_namespaces]
            sys_pods = [p for p in node.pods if p.namespace in system_namespaces]
            total_user_pods += len(user_pods)

            node_user_cpu = sum(p.cpu_request for p in user_pods)
            node_user_mem = sum(p.mem_request for p in user_pods)
            node_user_gpu = sum(p.gpu_request for p in user_pods)
            user_cpu_req += node_user_cpu
            user_mem_req += node_user_mem
            user_gpu_req += node_user_gpu

            has_user_pods = len(user_pods) > 0
            if has_user_pods:
                vms_active += 1
            else:
                vms_idle += 1

            if verbose:
                all_cpu = sum(p.cpu_request for p in node.pods)
                all_mem = sum(p.mem_request for p in node.pods)
                cpu_pct = (all_cpu / node.allocatable_cpu * 100) if node.allocatable_cpu else 0
                mem_pct = (all_mem / node.allocatable_mem * 100) if node.allocatable_mem else 0
                status = "ACTIVE" if has_user_pods else "IDLE"
                print(f"\n  VM: {node.name}  [{status}]")
                print(f"    Capacity:  CPU {node.allocatable_cpu:.0f}m, Mem {node.allocatable_mem:.0f}Mi"
                      + (f", GPU {node.allocatable_gpu}" if node.allocatable_gpu else ""))
                print(f"    Total req: CPU {all_cpu:.0f}m ({cpu_pct:.0f}%), Mem {all_mem:.0f}Mi ({mem_pct:.0f}%)")
                print(f"    System pods: {len(sys_pods)}")
                if user_pods:
                    print(f"    User pods ({len(user_pods)}):")
                    for p in user_pods:
                        print(f"      - {p.namespace}/{p.name}  "
                              f"(cpu={p.cpu_request:.0f}m, mem={p.mem_request:.0f}Mi"
                              f"{f', gpu={p.gpu_request}' if p.gpu_request else ''})")

        # ── VM Summary ──
        print(f"\n  --- VMs ---")
        print(f"  Running:   {len(pool_nodes)}")
        print(f"  Active:    {vms_active}  (have user pods)")
        print(f"  Idle:      {vms_idle}  (system daemonsets only)")

        # ── Pod Summary ──
        print(f"\n  --- User Pods ---")
        print(f"  Count:     {total_user_pods}")
        print(f"  Requests:  CPU {user_cpu_req:.0f}m, Mem {user_mem_req:.0f}Mi"
              + (f", GPU {user_gpu_req}" if user_gpu_req else ""))

        # ── VMs Actually Needed (bin-pack user pod requests into VM capacity) ──
        if pool_cfg and len(pool_nodes) > 0:
            ref_node = pool_nodes[0]
            ref_cpu = ref_node.allocatable_cpu
            ref_mem = ref_node.allocatable_mem
            ref_gpu = ref_node.allocatable_gpu

            vms_by_cpu = math.ceil(user_cpu_req / ref_cpu) if ref_cpu else 0
            vms_by_mem = math.ceil(user_mem_req / ref_mem) if ref_mem else 0
            vms_by_gpu = math.ceil(user_gpu_req / ref_gpu) if ref_gpu else 0
            vms_needed = max(vms_by_cpu, vms_by_mem, vms_by_gpu)

            # System pool always needs at least 1
            if pool_name == "sys":
                vms_needed = max(1, vms_needed)

            print(f"\n  --- VMs Needed (bin-pack user pod requests into {pool_cfg.vm_size}) ---")
            print(f"  Per-VM capacity: CPU {ref_cpu:.0f}m, Mem {ref_mem:.0f}Mi"
                  + (f", GPU {ref_gpu}" if ref_gpu else ""))
            print(f"  By CPU:    {vms_by_cpu}")
            print(f"  By Mem:    {vms_by_mem}")
            if ref_gpu:
                print(f"  By GPU:    {vms_by_gpu}")
            print(f"  Minimum:   {vms_needed}")
            print(f"  Running:   {len(pool_nodes)}")

            waste = len(pool_nodes) - vms_needed
            if waste > 0:
                scaledown_time = autoscaler_profile.get("scaleDownUnneededTime",
                                                        autoscaler_profile.get("scale-down-unneeded-time", "?"))
                scaledown_after_add = autoscaler_profile.get("scaleDownDelayAfterAdd",
                                                             autoscaler_profile.get("scale-down-delay-after-add", "?"))
                can_autoscale_down = pool_cfg.autoscaling and pool_cfg.min_count < len(pool_nodes)
                print(f"\n  >>> {waste} excess VM(s)")
                if can_autoscale_down:
                    print(f"      Autoscaler WILL remove idle VMs after they've been")
                    print(f"      unneeded for {scaledown_time} (scale-down-unneeded-time)")
                    print(f"      + cooldown of {scaledown_after_add} after last scale-up (scale-down-delay-after-add)")
                    target = max(pool_cfg.min_count, vms_needed)
                    print(f"      Expected to settle at: {target} VMs (min-count={pool_cfg.min_count})")
                else:
                    if not pool_cfg.autoscaling:
                        print(f"      Autoscaling is OFF — these won't be removed automatically")
                    elif pool_cfg.min_count >= len(pool_nodes):
                        print(f"      min-count={pool_cfg.min_count} prevents scale-down below current count")
                        print(f"      To allow scale-down: az aks nodepool update ... --min-count {vms_needed}")
            elif waste == 0:
                print(f"\n  >>> All VMs are needed")
            else:
                print(f"\n  >>> Cluster may need {-waste} more VM(s) to fit current pod requests")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate actual VM usage in AKS clusters."
    )
    parser.add_argument(
        "--config", "-c",
        default=".azure-config",
        help="Path to azure config file (default: .azure-config)",
    )
    parser.add_argument(
        "--nodepool", "-n",
        default=None,
        help="Only show a specific nodepool (e.g., sbx, sys)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show per-node pod details",
    )
    args = parser.parse_args()

    # Resolve config path relative to project root
    project_root = Path(__file__).resolve().parent.parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = load_config(str(config_path))
    rg = config.get("RESOURCE_GROUP")
    cluster = config.get("CLUSTER_NAME")
    if not rg or not cluster:
        print("Error: RESOURCE_GROUP and CLUSTER_NAME must be set in config", file=sys.stderr)
        sys.exit(1)

    print(f"Cluster: {cluster}  (resource group: {rg})")
    print(f"Config:  {config_path}")

    # Ensure kubectl is pointing to the right cluster
    try:
        run_cmd(["az", "aks", "get-credentials",
                 "--resource-group", rg, "--name", cluster,
                 "--overwrite-existing"], check=True)
    except subprocess.CalledProcessError:
        print("Warning: Could not refresh kubectl credentials. Using existing context.",
              file=sys.stderr)

    # Gather data
    print("\nFetching cluster and nodepool configurations...")
    nodepools = get_nodepool_info(rg, cluster)
    autoscaler_profile = get_autoscaler_profile(rg, cluster)

    print("Fetching node and pod data from cluster...")
    nodes = get_nodes()
    pods = get_pods()

    print(f"\nFound {len(nodes)} nodes, {len(pods)} running pods")

    print_autoscaler_profile(autoscaler_profile)
    compute_usage(nodes, pods, nodepools, autoscaler_profile,
                  target_pool=args.nodepool, verbose=args.verbose)
    print()


if __name__ == "__main__":
    main()
