"""Deployment files (Step 12): the production compose file, the Caddyfile, the settings
template, the deploy helper, the shell scripts and the Azure price script. No network, no
Docker: `docker compose config` and `caddy validate` run in CI (ci.yml, deploy-config)."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.prod.yml"
CADDYFILE = ROOT / "deploy" / "Caddyfile"
ENV_EXAMPLE = ROOT / "deploy" / "env.prod.example"
LONG_RUNNING = ("db", "api", "bot", "caddy")


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def env_example() -> dict[str, str]:
    pairs = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            pairs[key] = value
    return pairs


# --------------------------------------------------------------------------- compose


def test_only_caddy_publishes_ports_80_and_443(compose):
    published = {name: s.get("ports") for name, s in compose["services"].items() if s.get("ports")}
    assert published == {"caddy": ["80:80", "443:443"]}
    for name, service in compose["services"].items():
        assert "expose" not in service or name == "caddy"


def test_long_running_services_have_restart_memory_and_log_rotation(compose):
    for name in LONG_RUNNING:
        s = compose["services"][name]
        assert s["restart"] == "unless-stopped", name
        assert re.fullmatch(r"\d+[mg]", s["mem_limit"]), name
        assert s["logging"]["driver"] == "json-file", name
        assert s["logging"]["options"]["max-size"] and s["logging"]["options"]["max-file"], name


def test_memory_limits_fit_a_4_gib_vm(compose):
    def mib(value: str) -> int:
        return int(value[:-1]) * (1024 if value.endswith("g") else 1)

    total = sum(mib(compose["services"][n]["mem_limit"]) for n in LONG_RUNNING)
    assert total <= 3 * 1024  # leaves room for the OS; swap absorbs spikes
    # The API measured 1.00 GiB RSS (results/api_latency.md): its limit must leave headroom.
    assert mib(compose["services"]["api"]["mem_limit"]) >= 1536


def test_images_use_a_fixed_release_tag_or_digest(compose):
    text = COMPOSE.read_text(encoding="utf-8")
    assert ":latest" not in text
    for name in ("api", "bot", "migrate"):
        assert "${FIDEL_VERSION" in compose["services"][name]["image"], name
    for name in ("db", "caddy"):
        assert re.search(r"@sha256:[0-9a-f]{64}$", compose["services"][name]["image"]), name


def test_api_trusts_only_caddys_fixed_address(compose):
    caddy_ip = compose["services"]["caddy"]["networks"]["edge"]["ipv4_address"]
    subnet = compose["networks"]["edge"]["ipam"]["config"][0]["subnet"]
    assert compose["services"]["api"]["environment"]["TRUSTED_PROXIES"] == caddy_ip
    assert caddy_ip.rsplit(".", 1)[0] == subnet.split("/")[0].rsplit(".", 1)[0]


def test_mcp_host_and_webhook_follow_the_public_host_name(compose):
    api_env = compose["services"]["api"]["environment"]
    bot_env = compose["services"]["bot"]["environment"]
    assert api_env["MCP_ALLOWED_HOSTS"].startswith("${FIDEL_HOST")
    assert bot_env["TELEGRAM_WEBHOOK_URL"].startswith("https://${FIDEL_HOST")
    assert bot_env["TELEGRAM_WEBHOOK_URL"].endswith("/telegram")


def test_database_is_on_an_internal_network_only(compose):
    assert compose["networks"]["backend"]["internal"] is True
    assert compose["services"]["db"]["networks"] == ["backend"]
    assert "backend" not in compose["services"]["caddy"]["networks"]


def test_llm_cache_is_writable_by_the_api_and_read_only_for_the_bot(compose):
    api = compose["services"]["api"]["volumes"]
    bot = compose["services"]["bot"]["volumes"]
    assert "./data/llm_cache:/app/data/llm_cache" in api
    assert "./data/index:/app/data/index:ro" in api
    assert bot == ["./data/llm_cache:/app/data/llm_cache:ro"]


def test_migrate_is_a_one_off_tool_on_the_api_image(compose):
    m = compose["services"]["migrate"]
    assert m["profiles"] == ["tools"]
    assert m["image"] == compose["services"]["api"]["image"]
    assert m["command"] == ["python", "-m", "fidel.db.migrate"]


def test_every_compose_variable_is_in_the_settings_template():
    used = set(re.findall(r"\$\{([A-Z_]+)", COMPOSE.read_text(encoding="utf-8")))
    used.discard("FIDEL_ENV_FILE")  # validation only; defaults to .env
    missing = used - env_example().keys()
    assert not missing


# --------------------------------------------------------------------------- settings template


def test_secrets_are_placeholders_in_the_template():
    env = env_example()
    for name in (
        "POSTGRES_PASSWORD",
        "BOT_API_KEY",
        "MCP_API_KEY",
        "FEEDBACK_SALT",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
    ):
        assert env[name].startswith("your-"), name


def test_template_leaves_compose_managed_settings_out():
    env = env_example()
    for name in ("DATABASE_URL", "TRUSTED_PROXIES", "MCP_ALLOWED_HOSTS", "TELEGRAM_WEBHOOK_URL"):
        assert name not in env, name


# --------------------------------------------------------------------------- Caddy and images


def test_caddyfile_routes_the_webhook_to_the_bot_and_the_rest_to_the_api(compose):
    text = CADDYFILE.read_text(encoding="utf-8")
    port = compose["services"]["bot"]["environment"]["TELEGRAM_WEBHOOK_PORT"]
    assert "{$FIDEL_HOST}" in text
    assert re.search(r"handle /telegram \{\s*reverse_proxy bot:" + port, text)
    assert re.search(r"handle \{\s*reverse_proxy api:8000", text)
    assert "trusted_proxies" not in text  # Caddy is the first hop: it trusts no client header


def test_api_image_ships_the_migrations():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY migrations /app/migrations" in dockerfile
    assert "!migrations/" in (ROOT / ".dockerignore").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- deploy helper


def test_deploy_commands_pack_copy_and_update():
    deploy = load_script("deploy")
    steps = deploy.commands("v1.2.3", "fidel@vm.example", Path("dist/b.tar.gz"))
    assert steps[0][:4] == ["git", "archive", "--format=tar.gz", "-o"]
    assert steps[0][-3:] == ["v1.2.3", "docker-compose.prod.yml", "deploy"]
    assert steps[1] == [
        "scp",
        str(Path("dist/b.tar.gz")),
        "fidel@vm.example:/tmp/fidel-deploy-v1.2.3.tar.gz",
    ]
    assert steps[2][:2] == ["ssh", "fidel@vm.example"]
    assert steps[2][2].startswith("cd /opt/fidel && tar -xzf /tmp/fidel-deploy-v1.2.3.tar.gz")
    assert steps[2][2].endswith("&& bash deploy/update.sh v1.2.3")


def test_deploy_bundle_only_runs_nothing_on_the_vm():
    deploy = load_script("deploy")
    steps = deploy.commands("v1.2.3", "fidel@vm.example", Path("b.tgz"), bundle_only=True)
    assert "update.sh" not in steps[-1][2]


@pytest.mark.parametrize("tag", ["latest", "1.2.3", "v1.2", "v1.2.3-rc1", "v1.2.3; rm -rf /"])
def test_deploy_rejects_anything_but_a_release_tag(tag):
    deploy = load_script("deploy")
    with pytest.raises(SystemExit):
        deploy.commands(tag, "fidel@vm.example", Path("b.tgz"))


@pytest.mark.parametrize("host", ["", "-oProxyCommand=x", "fidel@vm example"])
def test_deploy_rejects_odd_hosts(host):
    deploy = load_script("deploy")
    with pytest.raises(SystemExit):
        deploy.commands("v1.2.3", host, Path("b.tgz"))


# --------------------------------------------------------------------------- shell scripts

posix_bash = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"),
    reason="needs a POSIX bash (runs in CI; on Windows `bash` may be WSL)",
)


@posix_bash
@pytest.mark.parametrize("tag", ["latest", "", "v1.2", "v1.2.3-rc1"])
def test_update_script_refuses_non_release_tags(tag, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("FIDEL_VERSION=v0.1.0\n")
    run = subprocess.run(
        ["bash", str(ROOT / "deploy" / "update.sh"), tag],
        env={"PATH": "/usr/bin:/bin", "ENV_FILE": str(env_file), "COMPOSE": "false"},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and "never latest" in run.stderr
    assert env_file.read_text() == "FIDEL_VERSION=v0.1.0\n"


def test_shellcheck_pinned_to_one_version_in_ci_and_locally():
    """The runner image's own shellcheck changes with the image; 0.11.0 and 0.12.0 disagree."""
    pin = re.compile(r"shellcheck-py==(\d+\.\d+\.\d+\.\d+)")
    poe = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    local = pin.findall(poe["tool"]["poe"]["tasks"]["shellcheck"]["cmd"])
    workflows = {
        path.name: path.read_text(encoding="utf-8")
        for path in (ROOT / ".github" / "workflows").glob("*.yml")
    }
    in_ci = set(pin.findall(workflows["ci.yml"]))
    assert len(local) == 1 and in_ci == set(local)
    for name, text in workflows.items():  # no bare `shellcheck` from the runner image anywhere
        for line in text.splitlines():
            if re.search(r"(^|[\s;&|])shellcheck\s", line.split("#")[0]):
                assert "uvx --from shellcheck-py==" in line, (name, line)


def test_sc2016_disabled_only_where_single_quotes_expand_in_the_container():
    """No global disable; each directive sits directly above an `sh -c '...$VAR...'` line."""
    directive = "# shellcheck disable=SC2016"
    found = 0
    for script in sorted((ROOT / "deploy").glob("*.sh")):
        lines = script.read_text(encoding="utf-8").splitlines()
        assert not any("disable=SC2016" in line and line.strip() != directive for line in lines)
        for i, line in enumerate(lines):
            if line.strip() == directive:
                found += 1
                assert "inside the db container" in lines[i - 1], script.name  # the reason
                assert re.search(r"sh -c '[^']*\$", lines[i + 1]), script.name
    assert found == 2
    assert not (ROOT / ".shellcheckrc").exists()


def test_update_script_recreates_caddy_after_the_restart():
    """Runs everywhere; the POSIX test below runs the script itself."""
    lines = [
        line.strip()
        for line in (ROOT / "deploy" / "update.sh").read_text(encoding="utf-8").splitlines()
        if line.startswith("$COMPOSE up")
    ]
    assert lines == [
        "$COMPOSE up -d --wait --wait-timeout 300",
        "$COMPOSE up -d --wait --wait-timeout 60 --force-recreate --no-deps caddy",
    ]
    caddy_mount = "./deploy/Caddyfile:/etc/caddy/Caddyfile:ro"  # why the recreate is needed
    compose = (ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    assert caddy_mount in compose


@posix_bash
def test_update_script_order_and_recreates_caddy(tmp_path):
    """A copy of deploy/ in tmp_path and a fake `docker compose` that records its calls."""
    (tmp_path / "deploy").mkdir()
    for name in ("update.sh", "backup.sh"):
        shutil.copy(ROOT / "deploy" / name, tmp_path / "deploy" / name)
    env_file = tmp_path / ".env"
    env_file.write_text("FIDEL_HOST=x.example\nFIDEL_VERSION=v0.1.0\n")
    log = tmp_path / "compose.log"
    fake = tmp_path / "fake-compose"
    fake.write_text('#!/bin/sh\necho "FIDEL_VERSION=${FIDEL_VERSION:-} $*" >> "$COMPOSE_LOG"\n')
    fake.chmod(0o755)
    run = subprocess.run(
        ["bash", str(tmp_path / "deploy" / "update.sh"), "v0.2.0"],
        env={"PATH": "/usr/bin:/bin", "COMPOSE": str(fake), "COMPOSE_LOG": str(log)},
        capture_output=True, text=True, cwd=tmp_path,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    calls = log.read_text().splitlines()
    assert calls == [
        'FIDEL_VERSION= exec -T db sh -c pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc',
        "FIDEL_VERSION= exec -T db pg_restore --list",
        "FIDEL_VERSION=v0.2.0 pull api bot",
        "FIDEL_VERSION=v0.2.0 run --rm migrate",
        "FIDEL_VERSION= up -d --wait --wait-timeout 300",
        # A new Caddy container, so a Caddyfile replaced by the update is the one it reads.
        "FIDEL_VERSION= up -d --wait --wait-timeout 60 --force-recreate --no-deps caddy",
        "FIDEL_VERSION= ps",
    ]
    assert env_file.read_text() == "FIDEL_HOST=x.example\nFIDEL_VERSION=v0.2.0\n"
    assert oct(env_file.stat().st_mode)[-3:] == "600"
    assert "v0.1.0 -> v0.2.0" in (tmp_path / "deploy" / "releases.log").read_text()
    assert "deploy/update.sh v0.1.0" in run.stdout  # the rollback hint


@posix_bash
def test_new_secrets_fills_placeholders_once_and_sets_mode_600(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(ENV_EXAMPLE.read_text(encoding="utf-8"))
    script = ROOT / "deploy" / "new-secrets.sh"
    first = subprocess.run(
        ["bash", str(script)], env={"PATH": "/usr/bin:/bin", "ENV_FILE": str(env_file)},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    values = env_file.read_text().splitlines()
    secrets = {k: v for k, _, v in (line.partition("=") for line in values)}
    for name in ("POSTGRES_PASSWORD", "BOT_API_KEY", "MCP_API_KEY", "FEEDBACK_SALT"):
        assert re.fullmatch(r"[0-9a-f]{64}", secrets[name]), name
        assert secrets[name] not in first.stdout  # names only, never values
    assert len({secrets[n] for n in ("BOT_API_KEY", "MCP_API_KEY", "FEEDBACK_SALT")}) == 3
    assert oct(env_file.stat().st_mode)[-3:] == "600"
    before = env_file.read_text()
    subprocess.run(
        ["bash", str(script)], env={"PATH": "/usr/bin:/bin", "ENV_FILE": str(env_file)},
        capture_output=True, check=True,
    )  # fmt: skip
    assert env_file.read_text() == before


# --------------------------------------------------------------------------- Azure prices


VM_ITEMS = [
    {"type": "Consumption", "productName": "Virtual Machines Basv2 Series Windows",
     "skuName": "B2als v2", "unitOfMeasure": "1 Hour", "retailPrice": 0.0524, "meterId": "w"},
    {"type": "Consumption", "productName": "Virtual Machines Basv2 Series",
     "skuName": "B2als v2 Spot", "unitOfMeasure": "1 Hour", "retailPrice": 0.01, "meterId": "s"},
    {"type": "Consumption", "productName": "Basv2 Series Cloud Services",
     "skuName": "B2als v2", "unitOfMeasure": "1 Hour", "retailPrice": 0.05, "meterId": "c"},
    {"type": "Consumption", "productName": "Virtual Machines Basv2 Series",
     "skuName": "B2als v2", "unitOfMeasure": "1 Hour", "retailPrice": 0.04, "meterId": "linux"},
]  # fmt: skip


def test_prices_pick_the_linux_on_demand_meter():
    prices = load_script("azure_prices")
    assert prices.linux_on_demand(VM_ITEMS)["meterId"] == "linux"
    assert prices.linux_on_demand(VM_ITEMS[:3]) is None


def test_prices_monthly_total_uses_730_hours():
    prices = load_script("azure_prices")
    m = prices.monthly(vm_hourly=0.04, disk_monthly=2.4, ip_hourly=0.005)
    assert m["vm"] == pytest.approx(29.2)
    assert m["public_ip"] == pytest.approx(3.65)
    assert m["total"] == pytest.approx(29.2 + 2.4 + 3.65)
    assert m["deallocated"] == pytest.approx(2.4 + 3.65)
    assert m["months_per_100_usd"] == pytest.approx(100 / m["total"])


def test_prices_fetch_follows_next_page_links():
    prices = load_script("azure_prices")
    pages = {
        prices.API: {"Items": [1, 2], "NextPageLink": "https://next"},
        "https://next": {"Items": [3], "NextPageLink": None},
    }
    calls = []

    def get(url, params):
        calls.append((url, params))
        return pages[url]

    assert prices.fetch("x eq 'y'", get) == [1, 2, 3]
    assert calls == [(prices.API, {"$filter": "x eq 'y'"}), ("https://next", None)]


def test_prices_region_rows_mark_sizes_a_region_lacks():
    prices = load_script("azure_prices")
    disk = {"productName": "Standard SSD Managed Disks", "meterName": "E4 LRS Disk",
            "retailPrice": 2.4, "meterId": "d"}  # fmt: skip
    ip = {"productName": "IP Addresses", "meterName": "Standard IPv4 Static Public IP",
          "retailPrice": 0.005, "meterId": "i"}  # fmt: skip

    def get(url, params):
        f = params["$filter"]
        if "Storage" in f:
            return {"Items": [disk]}
        if "Virtual Network" in f:
            return {"Items": [ip]}
        return {"Items": VM_ITEMS if "Standard_B2als_v2" in f else []}

    rows = prices.region_rows("westeurope", ["Standard_B2als_v2", "Standard_B2s"], get)
    assert rows[0]["monthly_usd"]["total"] == pytest.approx(0.04 * 730 + 2.4 + 0.005 * 730)
    assert rows[1]["missing"] == ["vm"]
    md = prices.render({"queried": "2026-12-22", "commit": "abc", "rows": rows})
    assert "| westeurope | Standard_B2als_v2 | 2 | 4 |" in md
    assert "not offered (vm)" in md
