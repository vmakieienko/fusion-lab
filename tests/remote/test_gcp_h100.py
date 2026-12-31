"""gcp_h100.sh failure handling, against a stubbed gcloud (no cloud, no GPU): what a paid session must never do.

Each test builds a throwaway repository with the scripts, stubs gcloud (compute ssh/scp included) and checks the
exit status contract (0 ok, 1 step failed or refused, 2 VM lost, 3 setup broken, 4 GPU dead, 5 no capacity), that
no VM is left behind, and that nothing runs that the stamps do not cover.
"""
import json
import sys
import time

import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import harness as H  # noqa: E402

FILES = ["scripts/remote", "scripts/3_pipeline/check_fresh.py"]
GCP = "scripts/remote/gcp_h100.sh"

BASE = [
    {"match": r"config get-value project", "out": "proj\n"},
    {"match": r"images describe-from-family", "out": "img1\n"},
    {"match": r"instances list", "out": ""},
    {"match": r"instances describe", "after": r"instances delete", "rc": 1,
     "err": "ERROR: The resource 'projects/proj/zones/zone-a/instances/fusion-lab-h100' was not found\n"},
    {"match": r"instances describe", "out": "RUNNING\n"},
]


@pytest.fixture
def env(tmp_path):
    repo = H.make_repo(tmp_path / "fl", FILES)
    st = H.Stubs(tmp_path)
    stamps = tmp_path / "stamps"
    stamps.mkdir()
    key = f"fl-{H.git(repo, 'rev-parse', '--short=12', 'HEAD')}_img1"
    (stamps / f"{key}.ok").write_text("x")
    (stamps / f"{key}.cpu.ok").write_text("x")
    e = st.env({"HOME": str(tmp_path / "home"), "REHEARSAL_DIR": str(stamps), "TARGET": "gcp", "ZONE": "zone-a",
                "WAIT_SSH_SECS": "5", "SSH_ATTEMPT_TIMEOUT": "2", "WAIT_SSH_POLL": "0", "DELETE_RETRY_SLEEP": "0",
                "DELETE_TRIES": "2", "RETRY_SLEEP": "0", "RESET_SLEEP": "0"})
    (tmp_path / "home").mkdir()
    return repo, st, e


def gcp(repo, e, *a, timeout=120):
    return H.run(["bash", str(repo / GCP), *a], e, timeout=timeout)


def deleted(st, zone="zone-a"):
    return st.calls("gcloud", rf"instances delete fusion-lab-h100 --zone {zone}")


def test_imagecheck_failure_after_create_exits_setup_and_deletes(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*imagecheck", "rc": 1, "out": "FAILED: nvidia module\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 3, err
    assert len(st.calls("gcloud", "instances create")) == 1
    assert deleted(st), "the VM that failed its setup was not deleted"
    assert not (repo / ".remote-gcp").exists()


def test_nvidia_smi_failure_after_create_exits_setup(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*nvidia-smi >/dev/null 2>&1 && break", "rc": 9}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 3, err
    assert deleted(st)


def test_no_capacity_is_exit_5_and_each_request_withdrawn(env):
    repo, st, e = env
    e.pop("ZONE")
    e["REGIONS"] = "r1"
    st.set([{"match": r"machine-types list", "out": "zone-a\nzone-b\n"},
            {"match": r"instances create", "rc": 1, "err": "ZONE_RESOURCE_POOL_EXHAUSTED\n"},
            {"match": r"instances describe", "rc": 1, "err": "was not found\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 5, err
    assert len(st.calls("gcloud", "instances create")) == 2
    assert deleted(st, "zone-a") and deleted(st, "zone-b")
    assert not (repo / ".remote-gcp").exists()


def test_unconfirmed_withdrawal_stops_before_next_zone(env):
    repo, st, e = env
    e.pop("ZONE")
    e["REGIONS"] = "r1"
    st.set([{"match": r"machine-types list", "out": "zone-a\nzone-b\n"},
            {"match": r"instances create", "rc": 1},
            {"match": r"instances delete", "rc": 1},
            {"match": r"instances describe", "out": "PROVISIONING\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc != 0 and rc != 5, err
    assert len(st.calls("gcloud", "instances create")) == 1, "tried another zone while a request may live"
    assert (repo / ".remote-gcp").read_text().strip() == "zone-a"


def test_interrupt_during_create_deletes_the_request(env):
    repo, st, e = env
    st.set([{"match": r"instances create", "sleep": 60}] + BASE)
    p = H.start(["bash", str(repo / GCP), "up"], e)
    assert H.wait_for(lambda: st.calls("gcloud", "instances create"))
    assert (repo / ".remote-gcp").read_text().strip() == "zone-a", "zone not recorded before the create"
    rc, out, err = H.interrupt(p)
    assert rc != 0
    assert deleted(st), err
    assert not (repo / ".remote-gcp").exists()


def test_interrupt_with_failing_delete_keeps_state_and_says_so(env):
    repo, st, e = env
    st.set([{"match": r"instances create", "sleep": 60}, {"match": r"instances delete", "rc": 1},
            {"match": r"instances describe", "out": "RUNNING\n"}] + BASE)
    p = H.start(["bash", str(repo / GCP), "up"], e)
    assert H.wait_for(lambda: st.calls("gcloud", "instances create"))
    rc, out, err = H.interrupt(p)
    assert rc != 0
    assert len(deleted(st)) == 2, "delete not retried"
    assert (repo / ".remote-gcp").exists(), "STATE removed although the VM may still exist"
    assert "COULD NOT CONFIRM" in err


def test_down_without_state_finds_the_vm_by_name(env):
    repo, st, e = env
    e.pop("ZONE")
    st.set([{"match": r"instances list", "out": "zone-c\n"},
            {"match": r"instances describe", "after": "instances delete", "rc": 1, "err": "was not found"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "down")
    assert rc == 0, err
    assert deleted(st, "zone-c")


def test_down_failure_is_not_success(env):
    repo, st, e = env
    (repo / ".remote-gcp").write_text("zone-a\n")
    st.set([{"match": r"instances delete", "rc": 1}, {"match": r"instances describe", "out": "RUNNING\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "down")
    assert rc != 0
    assert (repo / ".remote-gcp").exists()


def test_leftover_vm_refuses_create(env):
    repo, st, e = env
    st.set([{"match": r"instances list", "out": "zone-b\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 1, err
    assert not st.calls("gcloud", "instances create")


def test_ssh_to_unreachable_vm_is_bounded(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh", "sleep": 300}] + BASE)
    rc, out, err, secs = gcp(repo, e, "up", timeout=90)
    assert rc == 3, err
    assert secs < 60
    ssh = st.calls("gcloud", "compute ssh")[0]["args"]
    assert any("ConnectTimeout" in a for a in ssh) and any("ServerAliveInterval" in a for a in ssh)
    assert deleted(st)


def test_rehearsal_settings_never_reach_a_paid_run(env):
    repo, st, e = env
    st.set(BASE)
    e["REHEARSAL_GPU_FAULT_AFTER"] = "llama_rms_norm"
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 1 and "rehearsal settings" in err
    assert not st.calls("gcloud", "instances create")


def test_dirty_tree_blocks_a_paid_run(env, tmp_path):
    repo, st, e = env
    st.set(BASE)
    (repo / "scripts/remote/vm_guest.sh").write_text("# edited\n", encoding="utf-8")
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 1 and "uncommitted" in err
    assert not st.calls("gcloud", "instances create")


def test_dirty_paid_repo_blocks_a_paid_run(env, tmp_path):
    repo, st, e = env
    st.set(BASE)
    other = H.make_repo(tmp_path / "vpk", [])
    (other / "new_script.sh").write_text("x")
    e["PAID_REPOS"] = str(other)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 1 and "uncommitted" in err
    assert not st.calls("gcloud", "instances create")


def test_gpu_dead_before_the_pipeline_is_exit_4_not_preflight(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*vm_guest.sh probe", "rc": 1},
            {"match": r"compute ssh.*vm_guest.sh recover", "rc": 1}] + BASE)
    rc, out, err, _ = gcp(repo, e, "run")
    assert rc == 4, err
    assert not st.calls("gcloud", "machine_slug"), "asked PyTorch for the machine before probing the GPU"


def test_probe_without_connection_is_not_a_dead_gpu(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*vm_guest.sh probe", "rc": 255},
            {"match": r"instances describe", "out": "RUNNING\n"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "run")
    assert rc == 2, err


@pytest.mark.parametrize("status,want", [("RUNNING", 3), (None, 2)])
def test_ship_failure_fails_the_run(env, status, want):
    repo, st, e = env
    desc = ({"match": r"instances describe", "out": status + "\n"} if status else
            {"match": r"instances describe", "rc": 1, "err": "was not found"})
    st.set([{"match": r"compute scp", "rc": 1}, desc] + BASE)
    rc, out, err, _ = gcp(repo, e, "run")
    assert rc == want, err


def test_fetch_failure_fails(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*machine_slug", "out": "h100-80gb-hbm3-bf16\n"},
            {"match": r"compute ssh.*tar -czf", "out": "not a tar archive"}] + BASE)
    rc, out, err, _ = gcp(repo, e, "fetch")
    assert rc == 3, err
    assert len(st.calls("gcloud", r"compute ssh.*tar -czf")) == 3


def test_fresh_does_not_reship_local_results(env):
    """FRESH=1 used to delete the VM's copy and then ship the local (committed) results/<machine> again."""
    repo, st, e = env
    slug = "h100-80gb-hbm3-bf16"
    (repo / "results" / slug).mkdir(parents=True)
    (repo / "results" / slug / "x.json").write_text("{}")
    st.set([{"match": r"compute ssh.*machine_slug", "out": slug + "\n"},
            {"match": r"compute ssh.*import torch; torch.cuda.init", "rc": 1}] + BASE)
    e["FRESH"] = "1"
    rc, out, err, _ = gcp(repo, e, "run")
    assert rc == 3, err
    assert st.calls("gcloud", rf"rm -rf fusion-lab/results/{slug}")
    assert not st.calls("gcloud", r"tar -C fusion-lab -xzf"), "local results shipped despite FRESH=1"


def test_counters_restricted_is_setup_failure(env):
    repo, st, e = env
    st.set([{"match": r"compute ssh.*RmProfilingAdminOnly", "rc": 1}] + BASE)
    rc, out, err, _ = gcp(repo, e, "up")
    assert rc == 3, err
    assert deleted(st)


FIX = __import__("pathlib").Path(__file__).parent / "fixtures"
NCU_PATH = "/home/u/tools/cuda/bin/ncu"


# Real ncu 2026.4.1 outputs (all exited 0): the preflight must read the CSV, not the exit status.
@pytest.mark.parametrize("fixture,path,passes", [("ncu_2026.4.1_ok.txt", NCU_PATH, True),
                                                 ("ncu_2026.4.1_nomatch.txt", NCU_PATH, False),
                                                 ("ncu_2026.4.1_unknown_metric.txt", NCU_PATH, False),
                                                 ("ncu_2026.4.1_ok.txt", "/usr/local/cuda/bin/ncu", False)])
def test_ncu_preflight_needs_a_profiled_kernel_from_the_pinned_ncu(env, fixture, path, passes):
    repo, st, e = env
    out = f"NCU={path}\nVersion 2026.4.1.0 (build 1)\n" + (FIX / fixture).read_text()
    st.set([{"match": r"compute ssh.*--metrics gpu__time_duration\.sum", "out": out},   # first: it names ncu_path too
            {"match": r"compute ssh.*machine_slug", "out": "h100-80gb-hbm3-bf16\n"},
            {"match": r"compute ssh.*s/\^ncu_path=", "out": NCU_PATH + "\n"},
            {"match": r"compute ssh.*s/\^ncu_version=", "out": "2026.4.1.0\n"}] + BASE)
    rc, _, err, _ = gcp(repo, e, "run")
    assert rc == 3, err
    assert ("ncu preflight passed" in err) == passes, err[-2000:]
