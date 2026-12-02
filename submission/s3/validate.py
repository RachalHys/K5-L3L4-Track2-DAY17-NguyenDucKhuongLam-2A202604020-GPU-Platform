"""Extra consistency checks beyond run.py s3 check; run from the repository root."""
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "submission/s3"


def check(ok, message):
    if not ok:
        raise AssertionError(message)
    print("PASS:", message)


def main():
    d = yaml.safe_load((S3 / "design.yaml").read_text())
    m = json.loads((ROOT / d["evidence"]["from_s3"]["source"]).read_text())
    check(hashlib.sha256((S3 / "measure_serving.py").read_bytes()).hexdigest()
          == m["script_sha256"], "measurement script matches recorded hash")
    for path, key in (("lab/s1/pipeline.py", "pipeline_sha256"),
                      ("data/cifar10k.npz", "data_sha256"),
                      ("results/s1/ckpt_conv_bn_fusion.pt", "checkpoint_sha256")):
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == m[key], path + " source matches")
    for key in ("cpu_preprocess", "cpu_infer", "gpu_infer", "cpu_local_path", "gpu_local_path"):
        r = m[key]
        check(r["requests"] == len(r["request_s"]) == 320 and len(r["round_rps"]) == 5,
              key + " has all samples")
        check(math.isclose(r["mean_s"], sum(r["request_s"]) / 320)
              and r["min_round_rps"] == min(r["round_rps"]), key + " summary matches samples")
    docs = [doc for p in sorted((S3 / "manifests").glob("*.yaml"))
            for doc in yaml.safe_load_all(p.read_text())]
    deployments = {x["metadata"]["name"]: x for x in docs if x["kind"] == "Deployment"}
    services = {x["metadata"]["name"]: x for x in docs if x["kind"] == "Service"}
    hpas = {x["spec"]["scaleTargetRef"]["name"]: x["spec"] for x in docs
            if x["kind"] == "HorizontalPodAutoscaler"}
    for tier, name in zip(d["tiers"], ("logix-api", "logix-classifier")):
        measured = json.loads((ROOT / tier["measurement_source"]).read_text())
        r = measured[tier["measurement_key"]]
        check(tier["per_replica_rps"] == 10 * math.floor(r["min_round_rps"] / 10)
              and tier["latency_s"] == r["mean_s"], name + " sizing uses recorded measurement")
        check(tier["cold_start_headroom_requests"] == d["load"]["peak_rps"] * tier["cold_start_s"],
              name + " cold-start headroom")
        dep = deployments[name]["spec"]
        pod = dep["template"]["spec"]["containers"][0]
        check(dep["selector"]["matchLabels"] == dep["template"]["metadata"]["labels"]
              == services[name]["spec"]["selector"], name + " selectors match")
        check(dep["replicas"] == hpas[name]["minReplicas"] == tier["replicas_min"]
              <= tier["replicas_peak"] <= hpas[name]["maxReplicas"] == tier["max_replicas"],
              name + " replica bounds match")
        check(float(pod["resources"]["requests"]["cpu"]) == 1
              and float(pod["resources"]["limits"]["cpu"]) == 1
              and hpas[name]["metrics"][0]["resource"]["target"]["averageUtilization"]
              == round(100 * tier["target_util"]), name + " CPU and HPA match sizing")
        check(pod["readinessProbe"]["httpGet"]["path"] == "/ready"
              and pod["startupProbe"]["periodSeconds"] * pod["startupProbe"]["failureThreshold"]
              >= tier["cold_start_s"], name + " probe configuration")
        check(tier["gpu"]["per_replica"] == 0 and "nvidia.com/gpu" not in pod["resources"]["limits"],
              name + " CPU-only plan matches manifest")
    classifier = deployments["logix-classifier"]["spec"]["template"]["spec"]["containers"][0]
    env = {x["name"]: x["value"] for x in classifier["env"]}
    check(env["MODEL_SHA256"] == m["checkpoint_sha256"]
          and env["MODEL_VERSION"] == d["app"]["model_version"] and env["DEVICE"] == "cpu"
          and int(env["QUEUE_LIMIT"]) == d["resilience"]["model_queue_limit"]
          and int(env["QUEUE_TTL_MS"]) == d["resilience"]["model_queue_ttl_ms"],
          "model and queue contract matches design")
    api = deployments["logix-api"]["spec"]["template"]["spec"]["containers"][0]
    api_env = {x["name"]: x["value"] for x in api["env"]}
    check(int(api_env["MAX_IN_FLIGHT"]) == d["resilience"]["api_max_in_flight"]
          and int(api_env["PREPROCESS_QUEUE_TTL_MS"]) == d["resilience"]["api_preprocess_queue_ttl_ms"],
          "API admission limits match design")
    cost, load = d["cost"], d["load"]
    n_requests = load["average_rps_during_shift"] * load["active_hours_per_day"] * 3600
    check(n_requests == load["requests_per_day"] and load["peak_to_avg"]
          == load["peak_rps"] / load["average_rps_during_shift"], "load assumptions agree")
    for tag in ("min", "peak"):
        hours = sum(t["replicas_" + tag] for t in d["tiers"]) * cost["service_hours_per_day"]
        check(hours == cost["cpu_hours_per_day_" + tag]
              and cost["daily_usd_" + tag] == hours * cost["cpu_replica_hour_usd"]
              and cost["gpu_hours_per_day_" + tag] == 0, tag + " compute/day and zero GPU-hours")
    check(math.isclose(cost["usd_per_1k_requests"], cost["daily_usd_peak"] / n_requests * 1000),
          "cost per 1,000 requests")
    basis = cost["gpu_hour_basis"]
    gpu_rate = basis["reference_purchase_usd"] / (basis["lifetime_years"] * basis["hours_per_year"])
    gpu_rate += basis["power_budget_kw"] * basis["electricity_usd_kwh"]
    check(math.isclose(gpu_rate, cost["gpu_hour_usd"]), "GPU comparison unit cost follows stated assumptions")
    merged = d["alternatives"]["merged_cpu"]
    inputs = json.loads((ROOT / d["evidence"]["from_s3"]["input_sensitivity_source"]).read_text())
    check(merged["per_replica_rps"] == 10 * math.floor(inputs["cpu_local_path"]["min_round_rps"] / 10)
          and merged["daily_usd"] * 2 == cost["daily_usd_peak"], "cheaper alternative has measured basis")
    check(inputs["script_sha256"] == hashlib.sha256((S3 / "probe_inputs.py").read_bytes()).hexdigest()
          and inputs["measurement_helper_sha256"] == m["script_sha256"]
          and inputs["checkpoint_sha256"] == m["checkpoint_sha256"]
          and inputs["input"]["max_bytes"] <= load["input_max_bytes"], "high-detail input probe provenance and limits")
    check(math.isclose(cost["planning_daily_usd"], cost["daily_usd_peak"] * cost["planning_multiplier"])
          and math.isclose(cost["planning_usd_per_1k_requests"], cost["planning_daily_usd"] / n_requests * 1000),
          "cost sensitivity follows stated multiplier")
    check(sum(d["resilience"]["slo_budget_ms"].values()) == load["slo_p95_ms"], "SLO budget sums to target")
    probe = json.loads((ROOT / "results/s3/load_local.json").read_text())
    check(probe["script_sha256"] == hashlib.sha256((S3 / "probe_load.py").read_bytes()).hexdigest()
          and probe["helper_sha256"] == m["script_sha256"]
          and probe["checkpoint_sha256"] == m["checkpoint_sha256"], "load probe source and checkpoint match")
    for scenario in probe["scenarios"]:
        check(scenario["completed"] + scenario["expired"] + scenario["rejected_full"]
              == scenario["attempted"] and len(scenario["response_s"]) == scenario["completed"],
              str(scenario["rps"]) + " req/s accounts for all successes and failures")
    for scenario in inputs["load"]:
        check(scenario["completed"] + scenario["expired"] + scenario["rejected_full"]
              == scenario["attempted"], "high-detail " + str(scenario["rps"]) + " req/s accounts for all requests")
    print("All extra checks passed. These checks do not deploy or exercise HTTP readiness endpoints.")


if __name__ == "__main__":
    main()
