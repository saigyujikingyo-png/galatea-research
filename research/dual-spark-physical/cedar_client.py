#!/usr/bin/env python3
"""The operator's edge-only OpenSSH client. The descriptor and identity stay on the edge."""
import argparse
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from duplex_contract import OPERATOR_THREAD, PREP, ROLES, TAG, digest, fields, hexd, need, parse


MANAGEMENT = {role: os.environ.get("GALATEA_MANAGEMENT_" + role, "unconfigured.invalid") for role in ("A", "B")}
OPTIONS = (
    "IdentitiesOnly=yes", "IdentityAgent=none", "BatchMode=yes", "PreferredAuthentications=publickey",
    "StrictHostKeyChecking=yes", "UpdateHostKeys=no", "AddKeysToAgent=no", "ControlMaster=no",
    "ControlPath=none", "ClearAllForwardings=yes", "ForwardAgent=no", "ForwardX11=no",
    "PermitLocalCommand=no", "ConnectionAttempts=1", "ConnectTimeout=8",
)


def edge_prefix():
    location = os.environ.get("DUPLEX_CEDAR_SSH_PROFILE", "")
    pin = hexd(os.environ.get("DUPLEX_CEDAR_SSH_PROFILE_SHA256"))
    need(os.path.isabs(location), "edge SSH descriptor required")
    try:
        descriptor = os.open(location, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(descriptor, "rb") as stream:
            meta = os.fstat(stream.fileno())
            need(stat.S_ISREG(meta.st_mode) and stat.S_IMODE(meta.st_mode) == 0o600 and
                 meta.st_uid == os.geteuid() and 0 < meta.st_size <= 65536, "invalid edge SSH descriptor")
            content = stream.read(65537)
    except OSError:
        raise ValueError("cannot open edge SSH descriptor") from None
    need(digest(content) == pin, "edge SSH descriptor digest differs")
    profile = parse(content)
    fields(profile, ticket=TAG, owner_thread=OPERATOR_THREAD)
    prefix = profile.get("successful_prefix_before_user_at_host")
    lead = ["/usr/bin/ssh", "-F", "/dev/null", "-T", "-p", "22", "-i"]
    options = [part for option in OPTIONS for part in ("-o", option)]
    need(isinstance(prefix, list) and len(prefix) == len(lead) + 1 + len(options) and
         prefix[:len(lead)] == lead and prefix[len(lead) + 1:] == options, "unregistered OpenSSH prefix")
    identity = prefix[len(lead)]
    need(isinstance(identity, str) and os.path.isabs(identity) and identity.isprintable(),
         "invalid edge identity argument")
    return prefix


def ssh_argv(role, operation, issue_sha, bindings_sha):
    need(role in ROLES and operation in ("serve", "readback", "fetch"), "unregistered Codex operation")
    remote = ["/usr/bin/python3", "-I", "-B", str(PREP / "physical/duplex_node.py"), role, operation,
              hexd(issue_sha), hexd(bindings_sha)]
    if operation=="fetch":
        remote = ["/usr/bin/python3","-I","-B",str(PREP / "physical/duplex_return.py"),"target",role,
                  hexd(issue_sha),hexd(bindings_sha)]
    return [*edge_prefix(), "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=2",
            "site-operator@" + MANAGEMENT[role], *remote]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("operation", choices=("serve", "readback", "fetch"))
    parser.add_argument("issue_sha")
    parser.add_argument("bindings_sha")
    args = parser.parse_args()
    argv = ssh_argv(args.role, args.operation, args.issue_sha, args.bindings_sha)
    # OpenSSH can print the identity filename even during option parsing. Keep its
    # diagnostic stream off the job log. The node returns protocol errors on stdout.
    with open(os.devnull, "wb") as quiet:
        os.dup2(quiet.fileno(), 2)
    os.execv(argv[0], argv)
