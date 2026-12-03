#!/usr/bin/env python3
"""Check that every precision-templated public function has a double call site.

GLASS routines are templated on a precision type. A float-only test suite
leaves the double instantiation of a routine uncompiled and unchecked, so this
gate requires, for every documented function whose signature uses the
precision type, at least one call in a test driver that is instantiated in
double. A call is credited when

* its first explicit template argument is ``double``, or
* that argument is a type parameter (or the call deduces its types) and the
  driver has a double entry point: it starts ``main`` with
  ``glass_test_pop_f64`` or instantiates one of its own templates on
  ``double``.

The unit is a function (namespace + name), not an overload: the overload
inventory and its compile coverage live in api_contract_coverage.py. This is a
static presence check. Whether the double result is right is decided by the
tests themselves, which run each such driver in both precisions on a GPU.

Functions that cannot take part are listed, with a reason each, under
``double_exempt`` in test/api-coverage-policy.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import api_contract_coverage as acc  # noqa: E402

ROOT = acc.ROOT
PRECISION = re.compile(r"\bT\b")
DOUBLE_ENTRY = re.compile(r"\bglass_test_pop_f64\s*\(|\b[A-Za-z_]\w*\s*<\s*double\s*[,>]")
BUILTIN = {"float", "double", "int", "unsigned", "bool", "true", "false",
           "uint32_t", "int32_t", "size_t"}


def expand_name_macros(source: str) -> str:
    """Append, for every function-like macro that pastes a parameter in as a
    callee (``glass::block::FN<T>(...)``), one copy of its body per invocation
    with the parameters substituted. Two passes resolve one level of nesting."""
    define = re.compile(
        r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(([^)]*)\)((?:[^\n\\]|\\\n|\\.)*)", re.M)
    defined = {}
    for match in define.finditer(source):
        name, params, body = match.groups()
        named = [p.strip() for p in params.split(",") if p.strip() and p.strip() != "..."]
        defined[name] = (named, body.replace("\\\n", "\n"))
    # A macro matters when it pastes a parameter in as a callee, or forwards a
    # parameter to a macro that does.
    macros = {}
    grew = True
    while grew:
        grew = False
        for name, (named, body) in defined.items():
            if name in macros:
                continue
            pastes = any(re.search(r"::\s*" + re.escape(p) + r"\s*[<(]", body) for p in named)
            forwards = any(re.search(r"\b" + re.escape(m) + r"\s*\(", body) for m in macros)
            if pastes or forwards:
                macros[name] = (named, body)
                grew = True
    extra = []
    text = source
    for _ in range(2):
        grown = []
        for name, (params, body) in macros.items():
            for use in re.finditer(r"\b" + re.escape(name) + r"\s*\(", text):
                line_start = text.rfind("\n", 0, use.start()) + 1
                if re.match(r"[ \t]*#[ \t]*define\b", text[line_start:use.start() + 1]):
                    continue
                end = acc.balanced_end(text, use.end() - 1, "(", ")")
                if end is None:
                    continue
                args, depth, cur = [], 0, ""
                for char in text[use.end():end]:
                    if char in "(<[{": depth += 1
                    elif char in ")>]}": depth -= 1
                    if char == "," and depth == 0:
                        args.append(cur.strip()); cur = ""
                    else:
                        cur += char
                args.append(cur.strip())
                out = body
                for param, arg in zip(params, args):
                    out = re.sub(r"\b" + re.escape(param) + r"\b", arg, out)
                grown.append(out)
        if not grown:
            break
        text = "\n".join(grown)
        extra += grown
    # Keep line numbers of the real source intact: expansions go after it.
    return source + "\n" + "\n".join(extra)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml-dir", type=pathlib.Path, default=acc.DEFAULT_XML)
    parser.add_argument("--policy", type=pathlib.Path, default=acc.DEFAULT_POLICY)
    parser.add_argument("--list-gaps", action="store_true")
    parser.add_argument("--require-100", action="store_true")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    args.xml_dir = args.xml_dir.resolve()

    acc.ensure_xml(args.xml_dir)
    policy = json.loads(args.policy.resolve().read_text())
    exempt: dict[str, str] = policy.get("double_exempt", {})
    contracts = acc.load_contracts(args.xml_dir, policy)

    functions: dict[tuple[str, str], str] = {}
    for contract in contracts:
        if PRECISION.search(contract.signature):
            functions.setdefault((contract.surface, contract.name), contract.file)

    drivers = sorted((ROOT / "test" / "cuda").glob("*.cu"))
    double_drivers = {
        str(p.relative_to(ROOT)) for p in drivers
        if DOUBLE_ENTRY.search(acc.strip_comments_and_literals(p.read_text(errors="ignore")))
    }
    calls = acc.extract_calls(drivers, {name for _, name in functions},
                              transform=expand_name_macros)

    covered: dict[tuple[str, str], str] = {}
    for call in calls:
        head = call.template_head
        if head == "double":
            credited = True
        elif head is None or (re.fullmatch(r"[A-Za-z_]\w*", head) and head not in BUILTIN
                              and not head.isupper()) or head == "T":
            credited = call.file in double_drivers
        else:
            credited = False
        if not credited:
            continue
        surfaces = [call.surface] if call.surface != "glass::" else ["glass::", "glass::block::"]
        for surface in surfaces:
            key = (surface, call.name)
            if key in functions:
                covered.setdefault(key, f"{call.file}:{call.line}")

    unknown = sorted(set(exempt) - {s + n for s, n in functions})
    stale = sorted(s + n for s, n in covered if s + n in exempt)
    required = {k for k in functions if k[0] + k[1] not in exempt}
    gaps = sorted(required - set(covered))
    done = len(required) - len(gaps)
    pct = 100.0 * done / max(1, len(required))
    print(f"double-precision call sites: {done}/{len(required)} functions ({pct:.1f}%); "
          f"{len(exempt)} exempt")
    for key in unknown:
        print(f"  exemption names no precision-templated function: {key}")
    for key in stale:
        print(f"  exemption is stale (function now has a double call site): {key}")
    if args.list_gaps:
        for surface, name in gaps:
            print(f"  {surface}{name}  ({functions[(surface, name)]})")
    if args.json:
        args.json.resolve().write_text(json.dumps({
            "schemaVersion": 1,
            "label": "functions tested in double",
            "message": f"{done}/{len(required)} ({pct:.0f}%)",
            "color": "brightgreen" if not gaps else "red",
        }) + "\n")
    bad = bool(gaps or unknown or stale)
    return 1 if args.require_100 and bad else 0


if __name__ == "__main__":
    sys.exit(main())
