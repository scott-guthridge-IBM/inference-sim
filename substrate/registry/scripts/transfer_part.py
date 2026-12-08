#!/usr/bin/env python3
"""Write the A30's per-part coefficients, transferred from the A100 by a stated rule per family.

    python scripts/transfer_part.py            # rewrite the entries
    python scripts/transfer_part.py --check    # exit 1 if a file would change

WHY. No sweep this registry fits from measures an NVIDIA A30: AISimulate's systems/ tree has
no A30 directory, so none of the per-part writers (relane_gemm_envelope.py,
relane_attention_*.py, emit_primitives.py, fit_collectives.py) can emit an A30 row, and
without one a deployment on the A30 does not open (no coefficient applies to hardware=a30).
The A30 is the same GA100 die as the A100 (compute capability 8.0, the same compiled kernels),
cut to 56 of its 128 SMs and fed by 24 GB of HBM2 at 933 GB/s over a PCIe card. So the A30's
entries are the A100's, moved by a rule that says which number survives the cut.

WHAT. Separate entries scoped {hardware: [a30]}, method `transferred` (rank 3), fitted false,
each naming the scope it came from (transferred_from) and its rule (transfer_rule). The A100
entries are not touched, and the A30 is not added to their scopes: their writers find them by
that exact scope, so widening it would stop those writers refitting the A100 (their --check
would still pass). Every source here is `measured` or `vendor_spec`; a copy of an `assumed`
value would stay `assumed`, and the script refuses one rather than raise its rank.

THE RULES, one per family (RULES below):
  copy           the number is a property of the GA100 kernel or of the runtime, not of the
                 SM count or the memory system: a dimensionless efficiency the kernel applies
                 to the A30's own catalog peaks (gemm_eps_max_bf16, hbm_derate,
                 attention_prefill_work_scale), a per-launch floor (attention floors), a runtime
                 allowance (engine_workspace_bytes, nccl_communicator_bytes_*), or the PCIe Gen4 x16 host link both parts
                 share (host_link_bandwidth).
  bw_fraction    a byte rate is kept as the same fraction of the part's datasheet memory
                 bandwidth: attention_decode_rate is 0.660 of the A100's 2.039 TB/s, so 0.660 of
                 the A30's 0.933 TB/s. Copied unchanged it would be 1.44x the A30's peak, which
                 the SUB-5 datasheet-peak tests refuse.
  flop_per_byte  the GEMM knee (gemm_m_half_bf16, tokens) scales with the part's peak FLOPs per
                 byte of bandwidth: the knee is set by how fast operands reach the tensor
                 cores, which cost-model-primitives.yaml shows on H100/H200 (one die, the knee
                 tracks bandwidth). A30: 165 TF / 0.933 TB/s = 176.8 FLOP/B; A100-80: 312 /
                 2.039 = 153.0; so the knee is 1.156x, rounded to whole tokens.
  copy_nvlink    the 2-rank fp16 collective triples are copied unchanged so that a deployment
                 opens (the kernel needs one complete triple per op to build, at any width),
                 and are NOT a price for the A30: they were measured over the A100-SXM's NVLink
                 3, while A30s talk over PCIe Gen4 (or a 2-GPU NVLink bridge). At TP=1 no
                 collective is charged; a deployment with TP > 1 on the A30 is priced wrongly
                 by these entries until an A30 collective sweep replaces them.

WHAT IT DOES NOT CLAIM. Nothing here was timed on an A30. The bw_fraction and flop_per_byte
rules are hypotheses about what transfers along the cut; the holdout in
extrapolate_by_generation.py favours same-generation transfer over bandwidth scaling for the
attention families on the parts it could score, but no part in it is a cut-down sibling of
another, so it neither supports nor refutes these rules here. FITTED NOTHING: no end-to-end
result entered a value; the committed A100 entries and the two catalog hardware files are the
only inputs.

TO REPLACE IT. An A30 GEMM, attention and NCCL sweep, fitted by the per-part writers and
written as `measured`; rank 1 then wins over these entries, which can be dropped from TARGETS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coefficient_blocks as cb  # noqa: E402

REPO = HERE.parent
CATALOG = REPO.parent / "catalog" / "hardware"
COEFFS = REPO / "coefficients"

TO, FROM = "a30", "a100-80"
TO_SUFFIX, FROM_SUFFIX = "_a30", "_a100_80"   # collective names carry the part

SHEET = ("NVIDIA A30 Tensor Core GPU datasheet, MAR22 "
         "(https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/products/a30-gpu/pdf/a30-datasheet.pdf): "
         "165 TF dense BF16, 933 GB/s HBM2, PCIe Gen4 64 GB/s; catalog/hardware/a30.yaml")

# (set file, entry name as the A100 carries it, rule)
# Not the NCCL lane of the all-reduce (all_reduce_nccl): that lane holds only measured triples
# (test_allreduce_nccl_lane.py), and without it the kernel records the all_reduce_lane
# assumption, which prices nothing at TP=1.
COLLECTIVE_OPS = ("all_reduce", "all_gather", "reduce_scatter", "alltoall")
RULES = [
    ("cost-model-attention.yaml", "attention_decode_floor", "copy"),
    ("cost-model-attention.yaml", "attention_decode_rate", "bw_fraction"),
    ("cost-model-attention.yaml", "attention_prefill_floor", "copy"),
    ("cost-model-attention.yaml", "attention_prefill_work_scale", "copy"),
    ("cost-model-primitives.yaml", "gemm_eps_max_bf16", "copy"),
    ("cost-model-primitives.yaml", "gemm_m_half_bf16", "flop_per_byte"),
    ("cost-model-primitives.yaml", "hbm_derate", "copy"),
    ("cost-model-primitives.yaml", "host_link_bandwidth", "copy"),
    ("cost-model-primitives.yaml", "engine_workspace_bytes", "copy"),
    # What NCCL's communicator reserves per rank: without it no TP > 1 deployment on the A30
    # builds (memory occupancy refuses), so no A30 collective would ever be read.
    ("cost-model-primitives.yaml", "nccl_communicator_bytes_2rank", "copy"),
    ("cost-model-primitives.yaml", "nccl_communicator_bytes_4rank", "copy"),
    ("cost-model-primitives.yaml", "nccl_communicator_bytes_8rank", "copy"),
] + [
    ("cost-model-collectives.yaml", f"collective_{term}_{op}_fp16_2rank{FROM_SUFFIX}", "copy_nvlink")
    for op in COLLECTIVE_OPS for term in ("floor", "peak_rate", "transition_rate")
]

RULE_TEXT = {
    "copy": ("The value of the same coefficient on the A100 (GA100), used unchanged on the A30 "
             "(GA100, 56 of the die's 128 SMs, 933 GB/s HBM2, PCIe): same die, compute capability "
             "8.0 and compiled kernels, and the number is a property of the kernel or runtime that "
             "the SM cut and the memory system do not change -- a dimensionless efficiency applied "
             "to the A30's own catalog peaks, a per-launch floor, a runtime allowance, or the PCIe "
             "Gen4 x16 host link both parts share."),
    "bw_fraction": ("The A100's byte rate kept as the same fraction of the part's datasheet memory "
                    "bandwidth: value x (A30 BwPeakTBs / A100-80 BwPeakTBs), so the A30 keeps the "
                    "A100's fraction of its HBM peak (same die and kernel)."),
    "flop_per_byte": ("The A100's GEMM knee scaled by the parts' peak FLOPs per byte of bandwidth: "
                      "value x (A30 TFlopsPeak / BwPeakTBs) / (A100-80 TFlopsPeak / BwPeakTBs), "
                      "rounded to whole tokens; the knee is set by how fast operands reach the "
                      "tensor cores (cost-model-primitives.yaml, H100 against H200)."),
    "copy_nvlink": ("The A100-80's 2-rank fp16 triple, used unchanged so that a deployment on the "
                    "A30 opens; it is NOT a price for an A30 collective: it was measured over "
                    "NVLink 3 and A30s communicate over PCIe Gen4 or a two-GPU NVLink bridge. At "
                    "TP=1 no collective is charged."),
}


def hardware(chip: str) -> dict:
    return yaml.safe_load((CATALOG / f"{chip}.yaml").read_text())


def fmt(x: float) -> str:
    return repr(float(x)) if float(x) != int(x) else str(int(x))


def transferred_value(rule: str, v: float, to: dict, src: dict):
    if rule in ("copy", "copy_nvlink"):
        return v
    if rule == "bw_fraction":
        return round(v * to["BwPeakTBs"] / src["BwPeakTBs"])
    if rule == "flop_per_byte":
        return round(v * (to["TFlopsPeak"] / to["BwPeakTBs"]) / (src["TFlopsPeak"] / src["BwPeakTBs"]))
    raise SystemExit(f"unknown rule {rule}")


def source_entry(entries: list[dict], name: str) -> dict:
    """The one A100 entry of this name with no scope but hardware, of a method a transfer may
    carry. Two would make the transfer ambiguous; none means the A100 lost the coefficient."""
    hits = [b for e in entries for n, b in e.items()
            if n == name and FROM in ((b.get("scope") or {}).get("hardware") or [])
            and set(b["scope"]) == {"hardware"}]
    if len(hits) != 1:
        raise SystemExit(f"{name}: expected one {FROM} entry scoped by hardware alone, found {len(hits)}")
    if hits[0]["method"] not in ("measured", "vendor_spec"):
        raise SystemExit(f"{name}: the {FROM} entry is {hits[0]['method']}; a transfer may not raise "
                         "an assumption's rank (copy it as assumed through its own writer instead)")
    return hits[0]


def quoted(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def entry_lines(name: str, rule: str, src: dict, value, to_hw: dict, from_hw: dict) -> list[str]:
    new_name = name[: -len(FROM_SUFFIX)] + TO_SUFFIX if name.endswith(FROM_SUFFIX) else name
    from_scope = "hardware=" + ",".join(src["scope"]["hardware"])
    how = {"copy": "unchanged",
           "copy_nvlink": "unchanged",
           "bw_fraction": f"x {to_hw['BwPeakTBs']}/{from_hw['BwPeakTBs']} (TB/s)",
           "flop_per_byte": (f"x ({to_hw['TFlopsPeak']}/{to_hw['BwPeakTBs']}) / "
                             f"({from_hw['TFlopsPeak']}/{from_hw['BwPeakTBs']}) (TF per TB/s)")}[rule]
    rationale = (
        f"TRANSFERRED FROM THE A100, NOT MEASURED ON AN A30: {name} on {from_scope} "
        f"({src['method']}, {fmt(src['value'])} {src['units']}) moved {how} to {fmt(value)}. "
        f"{RULE_TEXT[rule]} No sweep in this registry measures an A30. VALIDITY: the A30 only. "
        "TO REPLACE IT: an A30 sweep of this family fitted by its per-part writer, written as "
        "measured. Reproduce with scripts/transfer_part.py.")
    lines = [
        f"  - {new_name}:",
        f"      value: {fmt(value)}",
        f"      units: {src['units']}",
        "      method: transferred",
        "      fitted: false",
        f"      scope: {{hardware: [{TO}]}}",
        f'      transferred_from: "{from_scope}"',
        f"      transfer_rule: {quoted(RULE_TEXT[rule])}",
        "      sources:",
    ]
    for s in src.get("sources") or []:
        lines.append(f"        - {{kind: {s['kind']}, cite: {quoted(s['cite'])}, role: supporting}}")
    lines.append(f"        - {{kind: datasheet, cite: {quoted(SHEET)}, role: primary}}")
    lines += ["      rationale: >", f"        {rationale}"]
    return lines


def render(path: Path, text: str) -> str:
    entries = yaml.safe_load(text)["coefficients"]
    to_hw, from_hw = hardware(TO), hardware(FROM)
    blocks = cb.split(text)
    for set_file, name, rule in RULES:
        if set_file != path.name:
            continue
        src = source_entry(entries, name)
        lines = entry_lines(name, rule, src, transferred_value(rule, src["value"], to_hw, from_hw),
                            to_hw, from_hw)
        cb.upsert(blocks, lines, after=lambda b, n=name: cb.name_of(b) == n)
    return cb.join(blocks)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if a file would change; write nothing")
    args = ap.parse_args(argv[1:])
    stale = []
    for set_file in sorted({f for f, _, _ in RULES}):
        path = COEFFS / set_file
        before = path.read_text(encoding="utf-8")
        after = render(path, before)
        if after != before:
            stale.append(set_file)
            if not args.check:
                path.write_text(after, encoding="utf-8")
    if args.check:
        if stale:
            print(f"{', '.join(stale)} would change", file=sys.stderr)
            return 1
        print(f"the {TO} transfer from {FROM} already matches")
        return 0
    print(f"{TO} transfer from {FROM}: {len(RULES)} entries; written {', '.join(stale) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
