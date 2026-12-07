# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read a completed HCU full-run artifact and plan or replay failed files."""

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import venv
import zipfile
from pathlib import Path, PurePosixPath


MARKER = "<!-- hcu-full-test-report -->"
TEST_ENV = {"PYTORCH_JIT", "NVTE_TORCH_COMPILE", "NVTE_FLASH_ATTN_V4",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO", "NVTE_FUSED_ATTN"}
NUMBER = re.compile(r"[1-9][0-9]*")
ROW_ID = re.compile(r"L[01]-[1-9][0-9]*")
TEST_PATH = re.compile(r"tests/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def parse_comment(body):
    words = shlex.split(body)
    if words == ["/hcu-test", "report"]:
        return {"command": "report"}
    check(len(words) >= 5 and words[:2] == ["/hcu-test", "rerun"] and words[3] == "--run",
          "Use /hcu-test report or /hcu-test rerun <IDs|all> --run <run ID>.")
    check(NUMBER.fullmatch(words[4]), "Invalid source run ID.")
    selection = words[2].split(",")
    check(selection == ["all"] or all(ROW_ID.fullmatch(item) for item in selection),
          "Invalid failed-file selection.")
    check(len(selection) == len(set(selection)), "A failed file ID was selected twice.")
    overrides = {}
    for index in range(5, len(words), 2):
        check(len(selection) == 1 and selection != ["all"], "Use --env with one file ID.")
        check(words[index] == "--env" and index + 1 < len(words), "Use --env NAME=VALUE.")
        key, separator, value = words[index + 1].partition("=")
        check(separator and key in TEST_ENV and value in {"0", "1"} and key not in overrides,
              "Expected a permitted, unique test variable with value 0 or 1.")
        overrides[key] = value
    return {"command": "rerun", "run": int(words[4]), "selection": selection, "env": overrides}


class ExternalRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        check(urllib.parse.urlsplit(newurl).scheme == "https", "Expected an HTTPS artifact redirect.")
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected and urllib.parse.urlsplit(request.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


class GitHub:
    def __init__(self):
        self.repository = os.environ["GITHUB_REPOSITORY"]
        self.root = f'{os.environ["GITHUB_API_URL"]}/repos/{self.repository}'
        self.web = f'https://github.com/{self.repository}'
        self.token = os.environ["GH_TOKEN"]
        self.opener = urllib.request.build_opener(ExternalRedirect())

    def request(self, path, method="GET", body=None, binary=False):
        request = urllib.request.Request(
            self.root + path, method=method,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json", "X-GitHub-Api-Version": "2022-11-28"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        with self.opener.open(request, timeout=60) as response:
            if binary:
                data = response.read(64 * 1024 * 1024 + 1)
                check(len(data) <= 64 * 1024 * 1024, "Prototype artifact exceeds 64 MiB.")
                return data
            return json.load(response)

    def pages(self, path, key=None):
        separator = "&" if "?" in path else "?"
        for page in range(1, 11):
            response = self.request(f"{path}{separator}per_page=100&page={page}")
            rows = response[key] if key else response
            yield from rows
            if len(rows) < 100:
                return
        raise ValueError("Search exceeded the prototype pagination limit.")

    def authorize(self, pr, comment_id):
        comment = self.request(f"/issues/comments/{comment_id}")
        check(comment["issue_url"] == f"{self.root}/issues/{pr}" and comment["user"]["type"] == "User",
              "The comment must be from a user on the specified PR.")
        command = parse_comment(comment["body"])
        user = urllib.parse.quote(comment["user"]["login"], safe="")
        permission = self.request(f"/collaborators/{user}/permission")["permission"]
        check(permission in {"admin", "maintain", "write"}, "The comment author needs repository write access.")
        pull = self.request(f"/pulls/{pr}")
        check(pull["state"] == "open" and pull["base"]["repo"]["full_name"] == self.repository
              and (pull["head"]["repo"] or {}).get("full_name") == self.repository,
              "The prototype accepts open PRs within this fork.")
        return command

    def full_artifact(self, pr, requested_run=None):
        name = f"hcu-full-pr-{pr}"
        workflow = os.environ["HCU_FULL_WORKFLOW"]
        artifacts = self.pages(f"/actions/artifacts?name={name}", "artifacts")
        candidates = sorted((item for item in artifacts if item["name"] == name and not item["expired"]),
                            key=lambda item: (item["created_at"], item["id"]), reverse=True)
        # An older run can finish after a newer one. Compare the source run IDs, not upload time.
        candidates.sort(key=lambda item: (item.get("workflow_run") or {}).get("id", 0), reverse=True)
        for item in candidates:
            run_id = (item.get("workflow_run") or {}).get("id")
            if not run_id or (requested_run is not None and run_id != requested_run):
                continue
            run = self.request(f"/actions/runs/{run_id}")
            if (run["path"].split("@", 1)[0] != workflow or run["status"] != "completed"
                or (run["head_repository"] or {}).get("full_name") != self.repository
                or run["head_branch"] != os.environ["HCU_FULL_BRANCH"]):
                continue
            archive = self.request(f'/actions/artifacts/{item["id"]}/zip', binary=True)
            with zipfile.ZipFile(io.BytesIO(archive)) as data:
                manifest = json.loads(data.read("manifest.json"))
            check(manifest["pr"] == pr and manifest["run_id"] == run_id and manifest["kind"] == "full",
                  "The full test manifest does not match this PR and run.")
            return manifest, archive
        raise ValueError("No eligible completed full run with a retained artifact was found for this PR.")

    def publish_report(self, pr, manifest, create=True):
        body = render_report(manifest, self.web)
        for comment in self.pages(f"/issues/{pr}/comments"):
            if comment["user"]["login"] == "github-actions[bot]" and comment["body"].startswith(MARKER):
                if comment["body"] == body:
                    return comment
                return self.request(f'/issues/comments/{comment["id"]}', "PATCH", {"body": body})
        if create:
            return self.request(f"/issues/{pr}/comments", "POST", {"body": body})


def render_report(manifest, repo_url):
    rows = manifest["failures"]
    status = "Failed" if rows else "Passed"
    run = manifest["run_id"]
    lines = [MARKER, "### HCU Full Test", "",
             f"[Run {run}]({repo_url}/actions/runs/{run}) · **{status}** · "
             f"Commit `{manifest['commit'][:12]}` · PyTorch `{manifest['torch']}` · DTK `{manifest['dtk']}`", ""]
    for level in ("L0", "L1"):
        failures = [item for item in rows if item["level"] == level]
        lines += ["<details>", f"<summary>{level} · {len(failures)} failed files</summary>", ""]
        if failures:
            lines += ["| ID | Test file | Runner / variant |", "| --- | --- | --- |"]
            lines += [f"| `{item['id']}` | `{item['file']}` | `{item['runner']}` / `{item['variant']}` |"
                      for item in failures]
        else:
            lines.append("No failed files.")
        lines += ["", "</details>", ""]
    if rows:
        lines += [f"`/hcu-test rerun {rows[0]['id']} --run {run}`", f"`/hcu-test rerun all --run {run}`"]
    return "\n".join(lines)


def prepare_replay(archive, manifest, command, output):
    rows = {item["id"]: item for item in manifest["failures"]}
    selected = list(rows) if command["selection"] == ["all"] else command["selection"]
    check(selected and all(item in rows for item in selected), "Select IDs from the source run's failure table.")
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(archive)) as data:
        wheel = manifest["wheel"]["file"]
        check(re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", wheel), "Invalid wheel name.")
        content = data.read(f"wheel/{wheel}")
        check(hashlib.sha256(content).hexdigest() == manifest["wheel"]["sha256"], "Source wheel hash differs.")
        (output / wheel).write_bytes(content)
        for test in {rows[item]["file"] for item in selected}:
            check(TEST_PATH.fullmatch(test), "Invalid test path in the source manifest.")
            destination = output / PurePosixPath(test)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data.read(f"source/{test}"))
    plan = {"source_run": manifest["run_id"], "wheel": wheel, "wheel_sha256": manifest["wheel"]["sha256"],
            "selected": [rows[item] for item in selected], "env": command["env"]}
    (output / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return plan


def replay(directory):
    directory = directory.resolve()
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    environment = os.environ.copy()
    environment.pop("GH_TOKEN", None)
    environment.pop("GITHUB_TOKEN", None)
    wheel = directory / plan["wheel"]
    check(hashlib.sha256(wheel.read_bytes()).hexdigest() == plan["wheel_sha256"], "Wheel hash changed before replay.")
    install = directory / "venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(install)
    python = install / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([python, "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", wheel],
                   check=True, env=environment)
    results = []
    for failure in plan["selected"]:
        tests = [python, "-m", "pytest", "-q", failure["file"], *failure.get("pytest_args", [])]
        completed = subprocess.run(tests, cwd=directory, env=environment | failure.get("env", {}) | plan["env"])
        status = "passed" if completed.returncode == 0 else "failed"
        results.append({"id": failure["id"], "file": failure["file"], "status": status})
    outcome = {"source_run": plan["source_run"], "wheel_sha256": plan["wheel_sha256"],
               "env": plan["env"], "results": results}
    (directory / "outcome.json").write_text(json.dumps(outcome), encoding="utf-8")
    print(json.dumps(outcome), flush=True)
    return 0 if all(item["status"] == "passed" for item in results) else 1


def publish_receipt(gh, pr, directory):
    run = int(os.environ["GITHUB_RUN_ID"])
    lines = ["### HCU File Retest", "", f"[Replay logs]({gh.web}/actions/runs/{run})", ""]
    for path in sorted(directory.rglob("outcome.json")):
        outcome = json.loads(path.read_text(encoding="utf-8"))
        source = int(outcome["source_run"])
        check(re.fullmatch(r"[a-f0-9]{64}", outcome["wheel_sha256"]), "Invalid replay wheel digest.")
        overrides = outcome["env"]
        check(all(key in TEST_ENV and value in {"0", "1"} for key, value in overrides.items()),
              "Invalid replay environment.")
        settings = ", ".join(f"{key}={value}" for key, value in overrides.items()) or "original settings"
        lines += [f"<details><summary>Source run {source} · {settings}</summary>", "",
                  f"Wheel SHA-256 `{outcome['wheel_sha256']}`", "", "| ID | File | Result |", "| --- | --- | --- |"]
        for item in outcome["results"]:
            check(ROW_ID.fullmatch(item["id"]) and TEST_PATH.fullmatch(item["file"])
                  and item["status"] in {"passed", "failed"}, "Invalid replay result row.")
            lines.append(f"| `{item['id']}` | `{item['file']}` | {item['status']} |")
        lines += ["", "</details>", ""]
    posted = gh.request(f"/issues/{pr}/comments", "POST", {"body": "\n".join(lines)})
    print(posted["html_url"])


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    comment = commands.add_parser("comment")
    comment.add_argument("pr", type=int)
    comment.add_argument("comment_id", type=int)
    comment.add_argument("--output", type=Path)
    refresh = commands.add_parser("refresh")
    refresh.add_argument("run_id", type=int)
    run = commands.add_parser("replay")
    run.add_argument("directory", type=Path)
    receipt = commands.add_parser("receipt")
    receipt.add_argument("pr", type=int)
    receipt.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        return replay(args.directory)
    gh = GitHub()
    if args.action == "receipt":
        publish_receipt(gh, args.pr, args.directory)
        return 0
    if args.action == "refresh":
        names = gh.pages(f"/actions/runs/{args.run_id}/artifacts", "artifacts")
        for item in names:
            match = re.fullmatch(r"hcu-full-pr-([1-9][0-9]*)", item["name"])
            if match:
                pr = int(match[1])
                gh.full_artifact(pr, args.run_id)
                latest, _ = gh.full_artifact(pr)
                posted = gh.publish_report(pr, latest, create=False)
                if posted:
                    print(json.dumps({"source_run": latest["run_id"], "report_comment_id": posted["id"],
                                      "report_url": posted["html_url"]}))
                break
        return 0
    command = gh.authorize(args.pr, args.comment_id)
    manifest, archive = gh.full_artifact(args.pr, command.get("run"))
    if command["command"] == "report":
        posted = gh.publish_report(args.pr, manifest)
        print(json.dumps({"source_run": manifest["run_id"], "report_comment_id": posted["id"],
                          "report_url": posted["html_url"], "failures": manifest["failures"]}))
    else:
        check(args.output, "A replay output directory is required.")
        print(json.dumps(prepare_replay(archive, manifest, command, args.output)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, urllib.error.URLError, zipfile.BadZipFile) as error:
        print(f"HCU retest: {error}", file=sys.stderr)
        sys.exit(1)
