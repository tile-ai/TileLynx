"""Decode the bounded device log. This module must work without TileLang or CUDA."""

from math import prod


def bounds(plan, domain, sites, target):
    grid, threads = domain["grid"], domain["threads"]
    if (
        any(
            len(d) != 3 or any(type(x) is not int or not 0 < x < 2**31 for x in d)
            for d in (grid, threads)
        )
        or prod(threads) > 1024
    ):
        raise ValueError("invalid frontend launch domain")
    if set(sites) != {p["id"] for p in plan["points"]}:
        raise ValueError("missing or unexpected writeback binding")
    total = 0
    for p in plan["points"]:
        site = sites[p["id"]]
        if (
            site["shape"] != target["shape"]
            or site["stride"] != target["stride"]
            or site["offset"] != 0
            or len(site["extent"]) != len(plan["query"])
            or any(type(n) is not int or not 0 < n < 2**63 for n in site["extent"])
        ):
            raise ValueError("writeback coordinate space differs from target")
        if p["access_spec"]["kind"] != "copy" and any(n != 1 for n in site["extent"]):
            raise ValueError("non-scalar extent at an element or atomic write")
        if type(site["representative"]) is not bool or (
            site["representative"] and (p["scopes"] or p["access_spec"]["kind"] != "copy")
        ):
            raise ValueError("invalid representative scope")
        total += prod(grid) * p["arrivals"] * (1 if site["representative"] else prod(threads))
    if total >= 2**63:
        raise ValueError("possible writeback counter overflow")
    return total


def _check_loops(point, coordinates, ordinals):
    start = 0
    for bounds, ordinal in zip(point["loop_bounds"], ordinals, strict=True):
        if "parallel" in bounds:
            sizes = bounds["parallel"]
            end = start + len(sizes)
            if ordinal or any(
                not 0 <= x < n for x, n in zip(coordinates[start:end], sizes, strict=True)
            ):
                raise ValueError("invalid parallel coordinate")
            start = end
        else:
            domain = range(*bounds["serial"])
            if not 1 <= ordinal <= len(domain) or coordinates[start] != domain[ordinal - 1]:
                raise ValueError("invalid serial coordinate or ordinal")
            start += 1
    if start != len(coordinates):
        raise ValueError("unexpected loop coordinate")


def decode(plan, target, token, evidence):
    domain, sites = evidence["domain"], evidence["sites"]
    maximum = bounds(plan, domain, sites, target)
    capacity, query = plan["capacity"], plan["query"]
    control, records = evidence["control"], evidence["records"]
    if (
        len(control) != 3
        or any(type(v) is not int for v in control)
        or control[0] != token
        or type(token) is not int
        or not 0 < token < 2**63
    ):
        raise ValueError("wrong execution marker")
    _, count, overflow = control
    if not 0 <= count <= maximum or overflow != int(count > capacity) or len(records) != capacity:
        raise ValueError("inconsistent hit count or overflow")
    rank = len(query)
    candidates, seen = [], set()
    for i, row in enumerate(records):
        if len(row) != plan["width"] or any(
            type(v) is not int or not -(2**63) <= v < 2**63 for v in row
        ):
            raise ValueError("invalid record format")
        if i >= count:
            if any(row):
                raise ValueError("dirty unused slot")
            continue
        valid, number = row[:2]
        if valid != 1 or not 0 <= number < len(plan["points"]):
            raise ValueError("missing slot or invalid writeback point")
        p = plan["points"][number]
        site = sites[p["id"]]
        block, thread, visit = row[2:5], row[5:8], row[8]
        if (
            any(not 0 <= x < n for x, n in zip(block + thread, domain["grid"] + domain["threads"]))
            or site["representative"]
            and any(thread)
            or not 0 <= visit < p["arrivals"]
        ):
            raise ValueError("out-of-domain write request")
        key = tuple(row[1:9])
        if key in seen:
            raise ValueError("duplicate write visit")
        seen.add(key)
        origin, extent = row[9 : 9 + rank], row[9 + rank : 9 + 2 * rank]
        if extent != site["extent"] or not all(
            0 <= q - x < n for q, x, n in zip(query, origin, extent)
        ):
            raise ValueError("write request misses query")
        a = 9 + 2 * rank
        b = a + p["coordinate_count"]
        c = b + p["ordinal_count"]
        if any(row[c:]):
            raise ValueError("invalid record padding")
        _check_loops(p, row[a:b], row[b:c])
        candidates.append(
            dict(
                point=p["id"],
                line=p["line"],
                kind=p["access_spec"]["kind"],
                block=block,
                thread=thread,
                visit=visit,
                origin=origin,
                extent=extent,
                representative=site["representative"],
                coordinates=row[a:b],
                ordinals=row[b:c],
            )
        )
    candidates.sort(key=lambda r: (r["point"], r["block"], r["thread"], r["visit"]))
    blocks = sorted({tuple(r["block"]) for r in candidates})
    status = (
        "truncated"
        if overflow
        else "no_observed_writer"
        if not count
        else "atomic_contributors"
        if any(r["kind"] == "atomic" for r in candidates)
        else "unique_cta"
        if len(blocks) == 1
        else "multiple_ctas"
    )
    return dict(
        status=status,
        coverage="truncated" if overflow else "complete",
        hits=count,
        ctas=[list(b) for b in blocks],
        candidates=candidates,
    )
