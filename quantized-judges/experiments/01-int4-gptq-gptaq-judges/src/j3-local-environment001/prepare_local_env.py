"""Guarded offline local environment planner/installer.

Pure stdlib. PLAN only writes an exclusive canonical plan. APPLY requires that
plan and a new venv/run root. No package imports, network, GPU, or model data.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

LOCK_KEYS = {"kind", "python_version", "python_version_info", "python_executable",
             "python_executable_sha256", "packages", "torch_imported",
             "transformers_imported"}
PKG_KEYS = {"name", "version", "requires"}
CORE_PINS = {"torch": "2.14.1+cu130", "transformers": "5.20.2",
             "gptqmodel": "7.8.0", "safetensors": "0.8.0"}
KNOWN_CORE_HASHES = {
    "transformers": "7ae75dbc1fb3922aff1b6c97b9e5479d6cf26fd86a8866bfb71324190479f807",
    "gptqmodel": "78956485bf57d98d1e768976107dd03e8139d37dc7ef27bddcb9192818edbe2b",
}
PYTHON_VERSION = (3, 11, 13)
LOCK_COUNT = 93
BOOTSTRAP = {"pip", "setuptools", "wheel"}
PLAN_SCHEMA = "j3-local-env-plan-v1"
DEFAULT_ALLOWED = ["$HOME/.venvs",
                   "$HOME/direct-int4-judge-001"]
ADDENDUM_SHA = "8f27f82facba74a612e5b371bf01a89c785692788fccfa4e875e89137076baf1"
HPC_PYTHON_VERSION = (3, 11, 13)
LOCAL_PYTHON_VERSION = (3, 11, 15)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _version3(text, label):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", str(text))
    if not m:
        raise ValueError(f"{label} must be exact X.Y.Z")
    return tuple(int(x) for x in m.groups())


def _glibc_tuple(text):
    m = re.fullmatch(r"(\d+)\.(\d+)", str(text))
    if not m:
        raise ValueError("glibc target must be exact major.minor")
    return tuple(int(x) for x in m.groups())


TARGET_META_KEYS = {"schema", "python_path", "python_sha256",
                    "python_version", "glibc", "soabi"}


def _target_metadata(args, interpreter):
    path = Path(getattr(args, "glibc_receipt", ""))
    if not str(path) or path.is_symlink() or not path.is_file():
        raise ValueError("closed target metadata receipt is required")
    receipt = _json_file(path)
    if not isinstance(receipt, dict) or set(receipt) != TARGET_META_KEYS:
        raise ValueError("target metadata receipt fields differ")
    if receipt["schema"] != "j3-local-target-metadata-v1":
        raise ValueError("target metadata receipt schema differs")
    if receipt["python_path"] != str(interpreter.resolve()):
        raise ValueError("target metadata interpreter path differs")
    if receipt["python_sha256"] != _sha_file(interpreter):
        raise ValueError("target metadata interpreter SHA differs")
    if receipt["python_version"] != "3.11.15":
        raise ValueError("target metadata Python is not approved 3.11.15")
    if not isinstance(receipt["soabi"], str) or not receipt["soabi"].startswith("cpython-311"):
        raise ValueError("target metadata SOABI is not CPython 3.11")
    glibc = _glibc_tuple(receipt["glibc"])
    if getattr(args, "glibc", None) and _glibc_tuple(args.glibc) != glibc:
        raise ValueError("--glibc differs from target metadata receipt")
    return glibc, path, receipt


def _write_excl(path, data):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise


def _fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _json_file(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON: {path}") from exc


def _validate_lock(lock):
    if not isinstance(lock, dict) or set(lock) != LOCK_KEYS:
        raise ValueError("lock fields differ")
    if lock["kind"] != "HPC_STDLIB_ONLY_INTERPRETER_AND_DIST_METADATA":
        raise ValueError("lock kind differs")
    if lock["python_version_info"] != list(PYTHON_VERSION):
        raise ValueError("lock Python must be 3.11.13")
    if not isinstance(lock["python_version"], str) or not lock["python_version"].startswith("3.11.13"):
        raise ValueError("lock Python version string differs")
    if lock["torch_imported"] is not False or lock["transformers_imported"] is not False:
        raise ValueError("lock must be stdlib-only metadata")
    if not isinstance(lock["packages"], list) or len(lock["packages"]) != LOCK_COUNT:
        raise ValueError("lock must contain exactly 93 packages")
    names = set()
    for pkg in lock["packages"]:
        if not isinstance(pkg, dict) or set(pkg) != PKG_KEYS:
            raise ValueError("lock package fields differ")
        if not isinstance(pkg["name"], str) or not pkg["name"]:
            raise ValueError("lock package name invalid")
        if not isinstance(pkg["version"], str) or not pkg["version"]:
            raise ValueError("lock package version invalid")
        if not isinstance(pkg["requires"], list) or any(not isinstance(x, str) for x in pkg["requires"]):
            raise ValueError("lock package requires invalid")
        key = _norm(pkg["name"])
        if key in names:
            raise ValueError("duplicate lock package")
        names.add(key)
    for name, version in CORE_PINS.items():
        found = [p["version"] for p in lock["packages"] if _norm(p["name"]) == name]
        if found != [version]:
            raise ValueError(f"core pin differs: {name}")
    return lock["packages"]


def _parse_wheel_name(name):
    if not name.endswith(".whl"):
        raise ValueError("not a wheel")
    parts = name[:-4].split("-")
    if len(parts) < 5:
        raise ValueError("wheel filename fields differ")
    dist, version = parts[0], parts[1]
    pytag, abitag, plat = parts[-3], parts[-2], parts[-1]
    return _norm(dist), version, pytag, abitag, plat


def _wheel_metadata(path, filename):
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            # Only a TOP-LEVEL <name-version>.dist-info/{METADATA,WHEEL}
            # identifies this wheel; nested vendored dist-info is not a root.
            metas = [n for n in names
                     if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
            wheels = [n for n in names
                      if n.count("/") == 1 and n.endswith(".dist-info/WHEEL")]
            if len(metas) != 1 or len(wheels) != 1:
                raise ValueError("wheel root dist-info cardinality")
            meta = zf.read(metas[0]).decode("utf-8")
            wheel = zf.read(wheels[0]).decode("utf-8")
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise ValueError("malformed wheel") from exc
    msg = Parser().parsestr(meta)
    names = msg.get_all("Name") or []
    versions = msg.get_all("Version") or []
    if len(names) != 1 or len(versions) != 1:
        raise ValueError("wheel METADATA duplicate/missing Name or Version")
    wheel_msg = Parser().parsestr(wheel)
    tags = wheel_msg.get_all("Tag") or []
    if not tags:
        raise ValueError("wheel WHEEL lacks Tag")
    return names[0].strip(), versions[0].strip(), [t.strip() for t in tags]


def _expand_tags(tags):
    expanded = set()
    for tag in tags:
        parts = tag.split("-")
        if len(parts) != 3:
            continue
        for py in parts[0].split("."):
            for abi in parts[1].split("."):
                for plat in parts[2].split("."):
                    expanded.add(f"{py}-{abi}-{plat}")
    return expanded


def _platform_ok(plat, target_glibc):
    if plat == "any":
        return True
    if plat == "linux_x86_64":
        return True
    if not plat.startswith("manylinux") or not plat.endswith("x86_64"):
        return False
    m = re.search(r"(?:manylinux_(\d+)_(\d+)|manylinux(2014|2010|1))_x86_64", plat)
    if not m:
        return False
    if m.group(3):
        need = {"2014": (2, 17), "2010": (2, 12), "1": (2, 5)}[m.group(3)]
    else:
        need = (int(m.group(1)), int(m.group(2)))
    return need <= target_glibc


def _compatible(tags, target_glibc):
    for tag in _expand_tags(tags):
        py, abi, plat = tag.split("-")
        if not _platform_ok(plat, target_glibc):
            continue
        if abi == "none":
            if py in ("py3", "py2.py3", "cp311"):
                return True
            m = re.fullmatch(r"py3(\d+)", py)
            if m and int(m.group(1)) <= 11:
                return True
        if abi == "abi3":
            m = re.fullmatch(r"cp3(\d+)", py)
            if m and int(m.group(1)) <= 11:
                return True
        if py == "cp311" and abi == "cp311":
            return True
    return False


def _scan_wheels(wheel_dir, target_glibc):
    wheel_dir = Path(wheel_dir)
    if wheel_dir.is_symlink() or not wheel_dir.is_dir():
        raise ValueError("wheel dir must be a non-symlink directory")
    candidates = {}
    rejected = []
    for path in sorted(wheel_dir.iterdir(), key=lambda p: p.name):
        if path.is_symlink() or not path.is_file() or not path.name.endswith(".whl"):
            continue
        try:
            dist, version, py, abi, plat = _parse_wheel_name(path.name)
            meta_name, meta_version, tags = _wheel_metadata(path, path.name)
            if _norm(meta_name) != dist or meta_version != version:
                raise ValueError("wheel metadata/name/version differs")
            filename_tags = _expand_tags([f"{py}-{abi}-{plat}"])
            metadata_tags = _expand_tags(tags)
            if not filename_tags <= metadata_tags:
                raise ValueError("expanded filename tags differ from WHEEL metadata Tag")
            compatible_tags = filename_tags & metadata_tags
            if not _compatible(compatible_tags, target_glibc):
                raise ValueError("wheel ABI/platform is not cp311 Linux x86_64 compatible")
            candidates.setdefault((dist, version), []).append({
                "filename": path.name, "path": str(path.resolve()),
                "sha256": _sha_file(path), "size": path.stat().st_size,
                "tags": tags, "dist": dist, "version": version,
            })
        except ValueError as exc:
            rejected.append({"filename": path.name, "reason": str(exc)})
    return candidates, rejected


def build_plan(args):
    lock_path = Path(args.lock)
    wheel_dir = Path(args.wheel_dir)
    interpreter = Path(args.python)
    if lock_path.is_symlink() or not lock_path.is_file():
        raise ValueError("lock must be non-symlink regular file")
    if interpreter.is_symlink() or not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError("verified interpreter must be executable regular non-symlink file")
    lock = _json_file(lock_path)
    packages = _validate_lock(lock)
    allowed_roots = args.allowed_root or DEFAULT_ALLOWED
    local_version = _version3(getattr(args, "local_python_version", "3.11.15"),
                              "local Python version")
    if local_version[:2] != HPC_PYTHON_VERSION[:2] or local_version != LOCAL_PYTHON_VERSION:
        raise ValueError("local target must be the approved CPython 3.11.15")
    addendum_path = Path(getattr(args, "addendum", ""))
    if not str(addendum_path) or addendum_path.is_symlink() or not addendum_path.is_file():
        raise ValueError("interpreter addendum must be a regular non-symlink file")
    if _sha_file(addendum_path) != ADDENDUM_SHA:
        raise ValueError("interpreter addendum SHA differs")
    target_glibc, target_receipt, target_receipt_obj = _target_metadata(args, interpreter)
    candidates, rejected = _scan_wheels(wheel_dir, target_glibc)
    selected = {}
    missing = []
    for pkg in packages:
        key = _norm(pkg["name"])
        matches = candidates.get((key, pkg["version"]), [])
        if not matches:
            missing.append({"name": pkg["name"], "version": pkg["version"],
                            "reason": "exact compatible wheel missing"})
            continue
        if len(matches) > 1:
            rejected.append({"filename": matches[0]["filename"],
                             "reason": f"ambiguous {len(matches)} wheels for {key}=={pkg['version']}"})
            missing.append({"name": pkg["name"], "version": pkg["version"],
                            "reason": "ambiguous same-version wheels"})
            continue
        wheel = matches[0]
        expected = KNOWN_CORE_HASHES.get(key)
        if expected and wheel["sha256"] != expected:
            rejected.append({"filename": wheel["filename"],
                             "reason": "known core wheel SHA differs"})
            missing.append({"name": pkg["name"], "version": pkg["version"],
                            "reason": "known core hash mismatch"})
            continue
        selected[key] = {**wheel, "name": pkg["name"], "version": pkg["version"],
                         "requires": pkg["requires"]}
    status = "PLAN_READY" if not missing else "PLAN_INCOMPLETE"
    install_lines = []
    for key in sorted(selected):
        wheel = selected[key]
        install_lines.append(f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}")
    plan = {
        "schema": PLAN_SCHEMA, "status": status,
        "lock_path": str(lock_path.resolve()), "lock_sha256": _sha_file(lock_path),
        "wheel_dir": str(wheel_dir.resolve()),
        "python_path": str(interpreter.resolve()), "python_sha256": _sha_file(interpreter),
        "hpc_python_version": "3.11.13",
        "local_python_version": "3.11.15",
        "python_version_required": "3.11.15",
        "addendum_path": str(addendum_path.resolve()),
        "addendum_sha256": ADDENDUM_SHA,
        "target_glibc": f"{target_glibc[0]}.{target_glibc[1]}",
        "target_metadata_path": str(target_receipt.resolve()),
        "target_metadata_sha256": _sha_file(target_receipt),
        "target_soabi": target_receipt_obj["soabi"],
        "venv_path": str(Path(args.venv).resolve()),
        "run_root": str(Path(args.run_root).resolve()),
        "allowed_roots": [str(Path(p).resolve()) for p in allowed_roots],
        "packages": packages, "wheels": selected,
        "install_lock": install_lines, "missing": missing,
        "rejected": rejected,
        "known_core_hashes": dict(KNOWN_CORE_HASHES),
    }
    return plan


def _plan_sha(plan):
    return _sha_bytes(_canonical(plan))


def _check_allowed(path, allowed_roots, label):
    p = Path(path)
    if p.exists() or p.is_symlink():
        raise ValueError(f"{label} already exists")
    for parent in [p, *p.parents]:
        if parent.is_symlink():
            raise ValueError(f"{label} has symlink component")
    if not any(p.resolve().is_relative_to(Path(root).resolve()) for root in allowed_roots):
        raise ValueError(f"{label} outside allowed roots")
    if not p.parent.is_dir():
        raise ValueError(f"{label} parent missing")
    return p


def plan_command(args):
    plan = build_plan(args)
    out = Path(args.plan)
    if out.is_symlink() or out.exists():
        raise ValueError("plan output already exists")
    if not out.parent.is_dir():
        raise ValueError("plan parent missing")
    _write_excl(out, _canonical(plan))
    _fsync_dir(out.parent)
    return plan


def _run(cmd, env=None):
    clean = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
             "PYTHONNOUSERSITE": "1", "PYTHONPATH": "", "PYTHONHOME": ""}
    if env:
        clean.update(env)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=clean,
                          stdin=subprocess.DEVNULL, check=False)
    return {"cmd": [str(x) for x in cmd], "returncode": proc.returncode,
            "stdout": proc.stdout, "stderr": proc.stderr}


def _receipt(runroot, name, payload):
    path = runroot / name
    _write_excl(path, _canonical(payload))
    _fsync_dir(runroot)
    return path


def _check_plan(plan_path, plan_sha, args):
    path = Path(plan_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("plan missing/symlink")
    if _sha_file(path) != plan_sha:
        raise ValueError("plan file SHA differs")
    plan = _json_file(path)
    if plan.get("schema") != PLAN_SCHEMA or plan.get("status") != "PLAN_READY":
        raise ValueError("plan is not PLAN_READY")
    if plan["lock_path"] != str(Path(args.lock).resolve()) or plan["wheel_dir"] != str(Path(args.wheel_dir).resolve()):
        raise ValueError("plan source paths differ")
    if plan["python_path"] != str(Path(args.python).resolve()) or plan["venv_path"] != str(Path(args.venv).resolve()):
        raise ValueError("plan interpreter/venv differs")
    if plan["run_root"] != str(Path(args.run_root).resolve()):
        raise ValueError("plan run root differs")
    for source in (Path(args.lock), Path(args.python), Path(plan["wheel_dir"])):
        if source.is_symlink():
            raise ValueError("plan source is a symlink")
    if plan["lock_sha256"] != _sha_file(args.lock) or plan["python_sha256"] != _sha_file(args.python):
        raise ValueError("lock/interpreter changed since plan")
    addendum = Path(plan["addendum_path"])
    if addendum.is_symlink() or not addendum.is_file() or _sha_file(addendum) != plan["addendum_sha256"]:
        raise ValueError("interpreter addendum changed since plan")
    if plan["addendum_sha256"] != ADDENDUM_SHA:
        raise ValueError("plan addendum SHA is not approved")
    if plan["hpc_python_version"] != "3.11.13" or plan["local_python_version"] != "3.11.15":
        raise ValueError("plan interpreter versions differ")
    if _version3(plan["local_python_version"], "local version") != LOCAL_PYTHON_VERSION:
        raise ValueError("plan local target is not approved 3.11.15")
    _glibc_tuple(plan["target_glibc"])
    target_receipt = Path(plan["target_metadata_path"])
    if (target_receipt.is_symlink() or not target_receipt.is_file()
            or _sha_file(target_receipt) != plan["target_metadata_sha256"]):
        raise ValueError("target metadata receipt changed since plan")
    target_obj = _json_file(target_receipt)
    if (not isinstance(target_obj, dict) or set(target_obj) != TARGET_META_KEYS
            or target_obj.get("schema") != "j3-local-target-metadata-v1"
            or target_obj.get("python_path") != plan["python_path"]
            or target_obj.get("python_sha256") != plan["python_sha256"]
            or target_obj.get("python_version") != plan["local_python_version"]
            or target_obj.get("glibc") != plan["target_glibc"]
            or target_obj.get("soabi") != plan["target_soabi"]):
        raise ValueError("target metadata receipt differs from plan")
    for key, wheel in plan["wheels"].items():
        if not Path(wheel["path"]).is_file() or _sha_file(wheel["path"]) != wheel["sha256"]:
            raise ValueError(f"wheel changed since plan: {key}")
    return plan


def apply_command(args):
    plan = _check_plan(args.plan, args.plan_sha256, args)
    allowed = [Path(p).resolve() for p in (args.allowed_root or DEFAULT_ALLOWED)]
    if [str(p) for p in allowed] != plan["allowed_roots"]:
        raise ValueError("allowed roots differ from plan")
    venv = _check_allowed(plan["venv_path"], allowed, "venv")
    runroot = _check_allowed(plan["run_root"], allowed, "run root")
    runroot.mkdir(mode=0o700)
    _fsync_dir(runroot.parent)
    _write_excl(runroot / "plan.json", _canonical(plan))
    _fsync_dir(runroot)
    started = {"schema": "j3-local-env-started-v1", "plan_sha256": args.plan_sha256,
               "venv_path": str(venv), "run_root": str(runroot),
               "utc": _utc(), "status": "STARTED"}
    _receipt(runroot, ".started.json", started)
    commands = []
    try:
        check = _run([str(Path(args.python)), "-I", "-S", "-c",
                      "import json,sys;print(json.dumps({'version':list(sys.version_info[:3]),"
                      "'executable':sys.executable}))"])
        commands.append(check)
        if check["returncode"] != 0:
            raise RuntimeError("interpreter version check failed")
        info = json.loads(check["stdout"].strip().splitlines()[-1])
        if info.get("version") != [3, 11, 15]:
            raise RuntimeError("target interpreter is not approved Python 3.11.15")
        if _sha_file(args.python) != plan["python_sha256"]:
            raise RuntimeError("interpreter changed before venv creation")
        create = _run([str(Path(args.python)), "-I", "-m", "venv", str(venv)])
        commands.append(create)
        if create["returncode"] != 0:
            raise RuntimeError("venv creation failed")
        lock_path = runroot / "install-lock.txt"
        _write_excl(lock_path, ("\n".join(plan["install_lock"]) + "\n").encode())
        py = venv / "bin" / "python"
        install = _run([str(py), "-I", "-m", "pip", "install", "--no-index",
                        "--no-deps", "--require-hashes", "--find-links",
                        plan["wheel_dir"], "-r", str(lock_path)])
        commands.append(install)
        if install["returncode"] != 0:
            raise RuntimeError("offline install failed")
        pipcheck = _run([str(py), "-I", "-m", "pip", "check"])
        commands.append(pipcheck)
        if pipcheck["returncode"] != 0:
            raise RuntimeError("pip check failed")
        inventory_script = ("import json,importlib.metadata as m;"
                            "print(json.dumps(sorted((d.metadata['Name'],d.version) "
                            "for d in m.distributions())))")
        inventory = _run([str(py), "-I", "-c", inventory_script])
        commands.append(inventory)
        if inventory["returncode"] != 0:
            raise RuntimeError("installed inventory failed")
        installed = json.loads(inventory["stdout"].strip().splitlines()[-1])
        if not isinstance(installed, list):
            raise RuntimeError("installed inventory must be a list")
        expected = {_norm(p["name"]): p["version"] for p in plan["packages"]}
        actual = {}
        extras = []
        for row in installed:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise RuntimeError("installed inventory row must be [name, version]")
            name, version = row
            if not isinstance(name, str) or not isinstance(version, str):
                raise RuntimeError("installed inventory name/version must be strings")
            key = _norm(name)
            if key in actual:
                raise RuntimeError(f"duplicate normalized installed distribution: {key}")
            if key in expected:
                actual[key] = version
            elif key not in BOOTSTRAP:
                extras.append({"name": name, "version": version})
        mismatches = [{"name": p["name"], "expected": p["version"],
                       "actual": actual.get(_norm(p["name"]))}
                      for p in plan["packages"] if actual.get(_norm(p["name"])) != p["version"]]
        if mismatches or extras:
            raise RuntimeError("runtime inventory differs from plan")
        _write_excl(runroot / "commands.json", _canonical(commands))
        _write_excl(runroot / "installed.json", _canonical({"installed": installed,
                                                           "bootstrap": sorted(BOOTSTRAP),
                                                           "extras": extras}))
        success = {"schema": "j3-local-env-success-v1", "status": "ENVIRONMENT_PREPARED_NOT_GPU_QUALIFIED",
                   "ready_for_fit": False, "plan_sha256": args.plan_sha256,
                   "venv_path": str(venv), "run_root": str(runroot),
                   "package_count": len(plan["packages"]),
                   "commands_sha256": _sha_file(runroot / "commands.json"),
                   "installed_sha256": _sha_file(runroot / "installed.json"),
                   "utc": _utc()}
        _receipt(runroot, "success.json", success)
        return success
    except BaseException as exc:
        _write_excl(runroot / "commands.json", _canonical(commands))
        failure = {"schema": "j3-local-env-failure-v1", "status": "FAILED",
                   "error_type": type(exc).__name__, "error": str(exc),
                   "plan_sha256": args.plan_sha256, "utc": _utc()}
        _receipt(runroot, "failure.json", failure)
        raise


def _utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--lock", required=True)
        p.add_argument("--wheel-dir", required=True)
        p.add_argument("--python", required=True)
        p.add_argument("--venv", required=True)
        p.add_argument("--run-root", required=True)
        p.add_argument("--plan", required=True)
        p.add_argument("--addendum", required=True)
        p.add_argument("--local-python-version", default="3.11.15")
        p.add_argument("--glibc-receipt", required=True)
        p.add_argument("--glibc", default=None)
        p.add_argument("--allowed-root", action="append", default=[])
        if name == "apply":
            p.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            plan = plan_command(args)
            print(json.dumps({"status": plan["status"], "plan_sha256": _plan_sha(plan),
                              "missing": plan["missing"]}, sort_keys=True))
        else:
            print(json.dumps(apply_command(args), sort_keys=True))
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
