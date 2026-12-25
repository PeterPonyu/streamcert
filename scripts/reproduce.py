"""Recomputes the results of the study from its data. DATA is the folder with source_data/ and results/.

    python scripts/reproduce.py tables DATA                     tables and figures from the recorded passes, compared with source_data/
    python scripts/reproduce.py passes DATA --pair NAME         repeats recorded passes over a stream, from the matching table of a pair
    python scripts/reproduce.py sampling DATA --pair NAME       repeats the random samples: reference radius and need
    python scripts/reproduce.py stretches DATA --pair NAME      repeats the calibration on contiguous stretches
    python scripts/reproduce.py checks DATA --pair NAME         repeats other tests and other labels on the same stretches
    python scripts/reproduce.py runs DATA --pair NAME           repeats the calibration on whole runs of images
    python scripts/reproduce.py built DATA                      passes over built streams whose mean losses sit at the limit

The names of the pairs are in results/pairs.csv. Each command has options: python scripts/reproduce.py passes --help
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # works without installation
from streamcert import RADII, MatchingTable, study  # noqa: E402

FOUR = ("one_radius", "centred", "learned", "union_bound")
LONG = 1.7                                        # a stream is long if it yields at least this many times the need of random sampling


# ------------------------------------------------------------------ files
def read(path):
    """The columns of a CSV file. An empty number means "never" or "no claim" and becomes infinite."""
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", newline="") as f:
        names, *rows = csv.reader(f)
    columns = {}
    for name, values in zip(names, zip(*rows)):
        try:
            columns[name] = np.array([float(v) if v else math.inf for v in values])
        except ValueError:
            columns[name] = np.array(values)
    return columns


def rows(columns):
    names = list(columns)
    return [dict(zip(names, values)) for values in zip(*(columns[n].tolist() for n in names))]


def source(data, item):
    """The file of a figure or table by the name behind its number: "runs" is table_A5_runs.csv and not figure_3_random_runs.csv."""
    return next(f for f in (data / "source_data").glob("*.csv") if re.fullmatch(rf"(figure|table)_[A-Z]?\d+_{item}\.csv", f.name))


def grouped(columns, keys):
    """Row numbers for every combination of the keys."""
    groups = {}
    for i, key in enumerate(zip(*(columns[k].tolist() for k in keys))):
        groups.setdefault(key, []).append(i)
    return groups


# ------------------------------------------------------------------ tables and figures from the recorded passes
def summary(file, keys, certificates):
    """(keys, certificate) -> medians over the passes; a pass that never claims counts as infinite."""
    columns, out = read(file), {}
    for key, i in grouped(columns, keys).items():
        for name in certificates:
            labels, first, radius, false = (columns[f"{name}_{what}"][i] for what in ("labels", "first", "radius", "false"))
            out[*key, name] = s = dict(labels=np.median(labels), first=np.median(first), radius=np.median(radius), false=int(false.sum()),
                                       share=float(np.isfinite(labels).mean()), passes=len(i))
            if "prefix_labels" in columns:
                s |= dict(prefix=np.median(columns["prefix_labels"][i]), total=np.median(columns["prefix_labels"][i] + labels))
    return out


class Study:
    """The recorded passes, summarised, and the quantities that the tables print."""

    def __init__(self, data):
        r = data / "results"
        self.data, self.info = data, {q["pair"]: q for q in rows(read(r / "pairs.csv"))}
        self.streams = [q for q, v in self.info.items() if v["in_streams"]]
        self.needs = {(q["pair"], q["limit"], q["delta"]): q for q in rows(read(r / "needs.csv"))}
        self.passes = summary(r / "passes_settings.csv.gz", ("pair", "p", "delta"), FOUR)
        self.others = summary(r / "passes_weights.csv.gz", ("pair", "p"), study.OTHER_WEIGHTS)
        self.short = summary(r / "passes_prefix.csv.gz", ("pair", "p", "prefix"), FOUR[:3])
        self.limits = summary(r / "passes_limits.csv.gz", ("pair", "limit"), FOUR)

    def need(self, pair, delta=0.05, limit=0.25):
        return self.needs[pair, limit, delta]["need"]

    def reference(self, pair):
        return self.needs[pair, 0.25, 0.05]["reference_radius"]

    def later_labels(self, pair, p):
        """Labels that the later three quarters of the stream yield on average."""
        n = int(self.info[pair]["scenes"])
        return round(p * (n - math.ceil(n / 4)))

    def live(self, p, delta=0.05):
        """Pairs on which some certificate claims the reference radius in the median pass."""
        return [q for q in self.streams if min(self.passes[q, p, delta, name]["labels"] for name in FOUR) < math.inf]

    def price(self, name, p, delta=0.05):
        """Median over the live pairs; random sampling is run at the same level."""
        return np.median([self.passes[q, p, delta, name]["labels"] / self.need(q, delta) for q in self.live(p, delta)])

    def total(self, pair, name, p, delta=0.05):
        s = self.passes[pair, p, delta, name]
        return s["total"] / (s["prefix"] + self.need(pair, delta))

    def total_price(self, name, p, delta=0.05):
        return np.median([self.total(q, name, p, delta) for q in self.live(p, delta)])

    def end(self, pair, name, p, delta=0.05):
        """Radius at the end over the reference radius; None if fewer than half of the passes claim the reference radius."""
        s = self.passes[pair, p, delta, name]
        return s["radius"] / self.reference(pair) if s["share"] >= 0.5 else None

    def final_radius(self, name, p, delta=0.05):
        ends = [self.end(q, name, p, delta) for q in self.streams]
        return np.median([x for x in ends if x is not None])


def over_pairs(labels, needs, live):
    """Pairs that claim, median price over the live pairs, smallest and largest price."""
    price = {q: labels[q] / needs[q] for q in labels}
    has = [x for x in price.values() if x < math.inf]
    return dict(pairs=len(has), price=np.median([price[q] for q in live]), price_low=min(has), price_high=max(has))


# Each of the following functions recomputes one file of source_data. It returns {values of the key columns: {column: value}}.
def versions(s):
    """Key: certificate, p."""
    one, sequence, out = read(s.data / "results/one_risk.csv"), read(s.data / "results/confidence_sequence.csv"), {}
    best = (sequence["cap"] == 1) & (sequence["centre"] == "forecast") & (sequence["rho"] == 1)
    single = {(q["pair"], q["p"], q["certificate"]): q for q in rows(one)}
    single |= {(q["pair"], q["p"], "confidence_sequence"): q for q in rows({k: v[best] for k, v in sequence.items()})}
    needs = {q: s.need(q) for q in s.streams}
    for p in (0.1, 0.5):
        for name in (*study.ONE_RISK, "confidence_sequence"):
            v = {q: single[q, p, name] for q in s.streams}
            out[name, p] = over_pairs({q: x["labels"] for q, x in v.items()}, needs, s.live(p)) | dict(false_passes=sum(x["false_passes"] for x in v.values()))
        for name in FOUR:
            v = {q: s.passes[q, p, 0.05, name] for q in s.streams}
            out[name, p] = over_pairs({q: x["labels"] for q, x in v.items()}, needs, s.live(p)) | dict(false_passes=sum(x["false"] for x in v.values()))
    return out


def certificates(s):
    """Key: certificate, p."""
    of_all_radii = weights(s)
    return {key: v | {k: of_all_radii[key][k] for k in ("first_claim", "final_radius") if key in of_all_radii} for key, v in versions(s).items()}


def weights(s):
    """Key: certificate, p."""
    out = {}
    for p in (0.1, 0.5):
        for name in ("centred", "union_bound", "learned", *study.OTHER_WEIGHTS):
            v = {q: s.passes[q, p, 0.05, name] if name in FOUR else s.others[q, p, name] for q in s.streams}
            has = [q for q in s.streams if v[q]["labels"] < math.inf]
            out[name, p] = over_pairs({q: x["labels"] for q, x in v.items()}, {q: s.need(q) for q in s.streams}, s.live(p)) | dict(
                first_claim=np.median([v[q]["first"] / s.needs[q, 0.25, 0.05]["first_report"] for q in s.live(p)]),
                final_radius=np.median([v[q]["radius"] / s.reference(q) for q in has]), false_passes=sum(x["false"] for x in v.values()))
    return out


def pairs(s):
    """Key: pair, p, certificate."""
    return {(q, p, name): dict(labels=s.later_labels(q, p), reference_radius=s.reference(q), need=s.need(q), price=v["labels"] / s.need(q),
                               claim_share=v["share"], false_passes=v["false"])
            for (q, p, delta, name), v in s.passes.items() if delta == 0.05 and p in (0.1, 0.5)}


def settings(s):
    """Key: p, delta, certificate."""
    return {(p, d, name): dict(pairs=sum(s.passes[q, p, d, name]["labels"] < math.inf for q in s.streams), price=s.price(name, p, d),
                               total_price=s.total_price(name, p, d), final_radius=s.final_radius(name, p, d),
                               false_passes=sum(s.passes[q, p, d, name]["false"] for q in s.streams))
            for p, d in sorted({(p, d) for _, p, d, _ in s.passes}) for name in FOUR}


def limit_prices(s):
    """Key: limit, certificate."""
    out = {}
    for limit in (0.15, 0.2, 0.25, 0.3, 0.4):
        sampled = [q for q in s.streams if s.needs[q, limit, 0.05]["first_report"] < math.inf]
        long = [q for q in sampled if s.later_labels(q, 0.1) >= LONG * s.need(q, limit=limit)]
        for name in FOUR:
            labels = {q: (s.passes[q, 0.1, 0.05, name] if limit == 0.25 else s.limits[q, limit, name])["labels"] for q in long}
            out[limit, name] = dict(pairs_random_sampling=len(sampled), long_streams=len(long)) | over_pairs(labels, {q: s.need(q, limit=limit) for q in long}, long)
    return out


def prefix(s):
    """Key: p, prefix, certificate."""
    out = {}
    for p in (0.1, 0.5):
        for name in FOUR[:3]:
            quarter = {q: s.passes[q, p, 0.05, name] for q in s.streams}
            base = [q for q in s.streams if quarter[q]["labels"] < math.inf]
            for m in ("25", "50", "100", "200", "quarter"):
                v = quarter if m == "quarter" else {q: s.short[q, p, float(m), name] for q in s.streams}
                out[p, m, name] = dict(
                    prefix_labels=np.median([x["prefix"] for x in v.values()]), pairs=sum(x["labels"] < math.inf for x in v.values()),
                    total_labels=np.median([x["total"] for x in v.values()]), ratio=np.median([v[q]["total"] / quarter[q]["total"] for q in base]),
                    total_price=np.median([v[q]["total"] / (v[q]["prefix"] + s.need(q)) for q in s.live(p)]),
                    final_radius=np.median([x["radius"] for x in v.values()]), false_passes=sum(x["false"] for x in v.values()))
    return out


def limits(s):
    """Key: pair, order, limit. The rows at the limit 0.25 need `stretches`, except those of MOT17."""
    columns, out = read(s.data / "results/stretches.csv.gz"), {}
    for key, i in grouped(columns, ("pair", "order", "limit")).items():
        n, k = len(i), int(columns["false_whole_set"][i].sum())
        out[key] = dict(starts=n, claim_share=np.isfinite(columns["radius"][i]).mean(), false=k, false_share=k / n,
                        low_95=beta.ppf(0.025, k, n - k + 1) if k else 0.0)
    return out


def stretch_checks(s):
    """Key: pair, kind."""
    columns, out = read(s.data / "results/stretch_checks.csv.gz"), {}
    for key, i in grouped(columns, ("pair", "kind")).items():
        radius, fdp, fnr = (columns[name][i] for name in ("radius", "mean_fdp", "mean_fnr"))
        claim, n = np.isfinite(radius), len(i)
        worse = np.maximum(fdp, fnr)[claim]
        false = worse[worse > 0.25]
        k = false.size
        out[key] = dict(starts=n, claims=int(claim.sum()), false=k, claim_share=claim.mean(), false_share=k / n, low_95=beta.ppf(0.025, k, n - k + 1) if k else 0.0,
                        high_95=beta.ppf(0.975, k + 1, n - k) if k < n else 1.0, fdp_too_high=int((fdp[claim] > 0.25).sum()), fnr_too_high=int((fnr[claim] > 0.25).sum()),
                        median_radius=np.median(radius[claim]) if claim.any() else math.inf,
                        worse_mean_if_false=np.median(false) if k else math.inf, worse_mean_if_false_90=np.quantile(false, 0.9) if k else math.inf)
    return out


def contiguous_stretches(s):
    """Key: pair, test. The rows of the betting test come from `stretches`."""
    return {(pair, "means"): dict(trials=v["starts"], claim_share=v["claim_share"], false_share=v["false_share"]) for (pair, kind), v in stretch_checks(s).items() if kind == "means"}


def random_runs(s):
    """Key: pair, run_length, unit_length. The three pairs of MOT17; the rows of the others come from `runs`."""
    columns, out = read(s.data / "results/street_video_runs.csv.gz"), {}
    for key, i in grouped(columns, ("pair", "run_length", "unit_length")).items():
        out[key] = dict(splits=len(i), claim_share=np.isfinite(columns["radius"][i]).mean(), false_share=columns["false"][i].mean())
    return out


def risk_control(s):
    """Key: rule, unit."""
    columns, out = read(s.data / "results/risk_control.csv"), {}
    for key, i in grouped(columns, ("rule", "unit")).items():
        level, n, above, mean = (columns[name][i] for name in ("level", "calibration_sets", "above_level", "mean_fnr"))
        at = lambda x: above[level == x].sum() / n[level == x].sum()  # noqa: E731
        out[key] = dict(share_above_0_15=at(0.15), share_above_0_25=at(0.25), share_above_0_35=at(0.35),
                        settings_above_5_percent=int((binom.sf(above - 1, n, 0.05) < 0.05 / len(i)).sum()),
                        largest_mean_minus_level=(mean - level)[np.isfinite(mean)].max())
    return out


def price(s):
    """Key: pair, p, certificate, prefix."""
    out = {}
    for (q, p, delta, name), v in s.passes.items():
        if q in s.streams and delta == 0.05 and name in ("one_radius", "learned"):
            n = s.later_labels(q, p)
            out[q, p, name, "quarter"] = dict(need=s.need(q), labels=n, labels_over_need=n / s.need(q), price=v["labels"] / s.need(q), claim_share=v["share"])
            if (p, name) == (0.5, "learned"):
                out[q, p, name, "50"] = dict(need=s.need(q), claim_share=s.short[q, p, 50, name]["share"])
    return out


def sensitivity(s):
    """Key: panel, pair, certificate, p, delta."""
    out, both = {}, ("one_radius", "learned")
    for p in (0.05, 0.1, 0.2, 0.3, 0.5):
        for q in s.streams:
            out["a", q, "one_radius", p, 0.05] = s.passes[q, p, 0.05, "one_radius"]["labels"] / s.need(q)
            out["c", q, "learned", p, 0.05] = s.end(q, "learned", p) or math.inf
            out["d", q, "one_radius", p, 0.05] = s.total(q, "one_radius", p)
        out["c", "median", "learned", p, 0.05] = s.final_radius("learned", p)
        for name in both:
            out["a", "median", name, p, 0.05], out["d", "median", name, p, 0.05] = s.price(name, p), s.total_price(name, p)
    for delta in (0.01, 0.05, 0.1):
        for q in s.live(0.1):
            out["b", q, "one_radius", 0.1, delta] = s.passes[q, 0.1, delta, "one_radius"]["labels"] / s.need(q, delta)
        for name in both:
            out["b", "median", name, 0.1, delta] = s.price(name, 0.1, delta)
    return {key: dict(value=value) for key, value in out.items()}


def tables(args):
    """Every value of source_data that follows from the recorded outcomes; the others come from the commands that repeat experiments."""
    s, worst = Study(args.data), 0.0
    for function in (contiguous_stretches, random_runs, price, sensitivity, certificates, limits, stretch_checks, weights, versions, pairs, settings, limit_prices, prefix, risk_control):
        new = function(s)
        if not new:
            print(f"{function.__name__}: not recomputed, because it needs the matching tables")
            continue
        file = source(args.data, function.__name__)
        columns = read(file)
        keys = [c.strip(" .") for c in function.__doc__.split("Key:")[1].split("\n")[0].split(".")[0].split(",")]
        n = total = 0
        largest = 0.0
        for row in rows(columns):
            mine = new.get(tuple(row[k] for k in keys))
            names = [c for c in row if mine and c in mine]
            total += len([c for c in row if any(c in v for v in new.values())])
            for c in names:
                x, y = float(mine[c]), row[c]
                largest = max(largest, 0.0 if x == y else abs(x - y) / max(abs(y), 1e-300) if math.isfinite(x + y) else math.inf)
                n += 1
        worst = max(worst, largest)
        print(f"{file.name:38s} {n:5d} of {total:5d} values recomputed, largest relative difference {largest:.1e}")
    if worst > 1e-4:                              # some of the recorded inputs have four decimals
        sys.exit("some values differ")


# ------------------------------------------------------------------ repeating the experiments
def pair_data(args):
    """Matching table, recorded needs and seeds of the pair."""
    path = args.data / "matching_tables" / f"{args.pair}.npz"
    if not path.exists():
        sys.exit(f"{path} is missing; the README says how to build a matching table")
    needs = {(q["limit"], q["delta"]): q for q in rows(read(args.data / "results/needs.csv")) if q["pair"] == args.pair}
    seeds = [q for q in rows(read(args.data / "results/seeds.csv")) if q["pair"] == args.pair]
    for q in seeds:
        q["seed"] = [int(v) for v in q["seed"].split()]
    return MatchingTable.load(path), needs, seeds


def column(radius):
    return int(np.abs(RADII - radius).argmin()) if math.isfinite(radius) else RADII.size


def passes(args):
    """Recorded passes over the stream, compared with their rows in results/."""
    table, needs, seeds = pair_data(args)
    reference = column(needs[args.limit, 0.05]["reference_radius"])
    if args.limit != 0.25:
        file, names, select = "passes_limits", FOUR, dict(limit=args.limit)
    elif args.prefix:
        file, names, select = "passes_prefix", FOUR[:3], dict(p=args.p, prefix=args.prefix)
    elif args.other_weights:
        file, names, select = "passes_weights", study.OTHER_WEIGHTS, dict(p=args.p)
    else:
        file, names, select = "passes_settings", FOUR, dict(p=args.p, delta=args.delta)
    columns = read(args.data / f"results/{file}.csv.gz")
    here = np.logical_and.reduce([columns[k] == v for k, v in (dict(pair=args.pair) | select).items()])
    recorded = rows({k: v[here] for k, v in columns.items()})
    truth = {q["pass_number"]: q for q in rows(read(args.data / "results/street_video_passes.csv.gz"))
             if file == "passes_settings" and (q["pair"], q["p"]) == (args.pair, args.p)}                                       # only for MOT17
    blocks = [q for q in seeds if q["what"] == "passes" and (q["p"], q["delta"], q["limit"]) == (args.p, args.delta, args.limit)]
    if not recorded or not blocks:
        sys.exit("this setting was not part of the study; see results/seeds.csv")
    n = table.n_scenes
    length = max(1, min(round(args.prefix / args.p), n // 2)) if args.prefix else None
    draws = [(q["seed"], i) for q in blocks for i in range(int(q["count"]))][:args.count]
    equal = 0
    for old, (seed, i) in zip(recorded, draws):
        x = study.Pass.drawn(table, args.p, [*seed, i], args.limit, length)
        if x.tuning.size:
            held = x.held(reference, names, args.delta)
            new = {name: x.outcome(held[name], reference) for name in names}
        else:
            new = dict.fromkeys(names, (math.inf, math.inf, RADII.size, False))
        same = all(tuple(old[f"{name}_{what}"] if what != "radius" else column(old[f"{name}_radius"]) for what in ("labels", "first", "radius", "false"))
                   == new[name] for name in names)
        if truth:
            q = truth[old["pass_number"]]
            same &= (q["threshold"], column(q["true_radius"])) == (x.threshold, x.truth[-1]) and abs(q["true_share"] - (x.truth <= reference).mean()) < 1e-6
        equal += same
        if args.show or not same:
            print(f"pass {int(old['pass_number'])}: " + "; ".join(f"{name}: {a:g} labels, first claim after {b:g}" for name, (a, b, _, _) in new.items()))
    print(f"{args.pair}, p = {args.p:g}, delta = {args.delta:g}, limit = {args.limit:g}: {equal} of {len(draws)} passes equal the recorded ones")
    return equal == len(draws)


def sampling(args):
    """All random samples of a pair: the reference radius, its need and the need for a report at any radius."""
    table, needs, seeds = pair_data(args)
    p, tuning = 0.5 if args.delta == 0.05 else 0.1, math.ceil(table.n_scenes / 4)
    sizes = study.sample_sizes(round(p * (table.n_scenes - tuning)))
    blocks = [q for q in seeds if q["what"] == "random samples" and (q["delta"], q["limit"]) == (args.delta, args.limit)]
    draws = [study.random_sample(table, max(1, round(p * tuning)), sizes, [*q["seed"], i], args.limit, args.delta) for q in blocks for i in range(int(q["count"]))]
    old = needs[args.limit, args.delta]
    reference, need, first = study.reference_radius(sizes, draws)
    if args.delta != 0.05:                                                          # the radius is that of the level 0.05
        reference = column(old["reference_radius"])
        need = study.size_at_half(sizes, (np.array(draws) <= reference).mean(axis=0))
    new = dict(reference_radius=math.inf if reference is None else RADII[reference], need=need, first_report=first)
    print(f"{args.pair}, {len(draws)} random samples: " + ", ".join(f"{k} {v:.4g} (recorded {old[k]:.4g})" for k, v in new.items()))
    return all(new[k] == old[k] or abs(new[k] - old[k]) <= 1e-5 * abs(old[k]) for k in new)


def starting_points(n, seed):
    """1,000 random ones; on the small sets, which have no seed for them, every scene."""
    return np.random.default_rng(seed["starting points"]).integers(0, n, 1000) if "starting points" in seed else np.arange(n)


def stretches(args):
    """Contiguous stretches in the stored or a permuted order: share of the starting points whose claim is false of the whole set."""
    table, _, seeds = pair_data(args)
    n, seed = table.n_scenes, {q["what"]: q["seed"] for q in seeds}
    starts = starting_points(n, seed)
    order = np.random.default_rng(seed["permutation"]).permutation(n) if args.order == "permuted" else np.arange(n)
    new = [study.stretch(table, order, int(start), args.limit) or (RADII.size, False, False, False) for start in starts[:args.count]]
    false = np.array([v[1:] for v in new])
    print(f"{args.pair}, {args.order} order, limit {args.limit:g}, {len(new)} starting points: " + ", ".join(
        f"{100 * share:.1f}% false of the {name}" for name, share in zip(("whole set", "own stretch", "unread scenes"), false.mean(axis=0))))
    old = [q for q in rows(read(args.data / "results/stretches.csv.gz")) if (q["pair"], q["order"], q["limit"]) == (args.pair, args.order, args.limit)]
    if not old:                                                                     # at the limit 0.25 only the numbers of false claims are recorded
        old = next(q for q in rows(read(source(args.data, "stretches"))) if (q["pair"], q["order"]) == (args.pair, args.order))
        print(f"recorded over {old['starts']:.0f} starting points: {100 * old['share_whole_set']:.1f}%, {100 * old['share_own_stretch']:.1f}%, "
              f"{100 * old['share_unread_scenes']:.1f}%")
        return len(new) < old["starts"] or false.sum(axis=0).tolist() == [old["false_whole_set"], old["false_own_stretch"], old["false_unread_scenes"]]
    by_start = {q["start"]: (column(q["radius"]), *(bool(q[f"false_{x}"]) for x in ("whole_set", "own_stretch", "unread_scenes"))) for q in old}
    equal = sum(by_start[start] == v for start, v in zip(starts.tolist(), new))
    print(f"{equal} of {len(new)} equal the recorded ones")
    return equal == len(new)


def checks(args):
    """Other tests and other labels on contiguous stretches in stored order, compared with the rows of results/stretch_checks.csv.gz."""
    table, _, seeds = pair_data(args)
    seed, recorded = {q["what"]: q["seed"] for q in seeds}, {}
    for q in rows(read(args.data / "results/stretch_checks.csv.gz")):
        if q["pair"] == args.pair:
            recorded.setdefault(q["kind"], []).append(q)
    if not recorded:
        sys.exit(f"these calibrations were not run on {args.pair}")
    n, equal, false = min(args.count, len(recorded["betting"])), 0, dict.fromkeys(recorded, 0)
    for i, start in enumerate(starting_points(table.n_scenes, seed)[:n].tolist()):
        for kind, (threshold, k) in study.calibrations(table, start, [*seed["other calibrations"], i]).items():
            old, means = recorded[kind][i], [math.inf] * 2 if k is None else [loss[:, k].mean() for loss in table.losses(threshold)]
            same = (old["start"], old["threshold"], column(old["radius"])) == (start, threshold, RADII.size if k is None else k)
            equal += same and all(x == y or abs(x - y) < 1e-6 for x, y in zip(means, (old["mean_fdp"], old["mean_fnr"])))      # recorded with eight decimals
            false[kind] += k is not None and max(means) > 0.25
    print(f"{args.pair}, starting points with a claim that is false of the whole set\n             first {n:4d}   all {len(recorded['betting'])}")
    for kind, k in false.items():
        old = [q["radius"] < math.inf and max(q["mean_fdp"], q["mean_fnr"]) > 0.25 for q in recorded[kind]]
        print(f"  {kind:9s} {100 * k / n:8.1f}% {100 * np.mean(old):8.1f}% (recorded)")
    print(f"{equal} of {n * len(false)} calibrations equal the recorded ones")
    return equal == n * len(false)


def runs(args):
    """Whole runs of images are drawn, and units of one or more consecutive images are counted."""
    table, _, seeds = pair_data(args)
    splits = {(q["unit_length"], q["block"], q["split"]): (column(q["radius"]), bool(q["false"]))
              for q in rows(read(args.data / "results/street_video_runs.csv.gz")) if (q["pair"], q["run_length"]) == (args.pair, args.run)}   # only for MOT17
    units = {10: (1, 10), 20: (1, 20), 50: (1, 50), 100: (1, 100), 200: (1, 10, 20, 50, 100, 200)}[args.run]
    units = [b for b in units if not splits or (b, 0, 0) in splits]
    blocks = [q for q in seeds if q["what"] == "runs" and q["run_length"] == args.run]
    left, result, equal = args.count, {b: [] for b in units}, 0
    for q in blocks:
        if left > 0:
            part = study.draw_runs(table, args.run, units, q["seed"][0], min(left, int(q["count"])))
            left -= int(q["count"])
            for b in units:
                result[b] += part[b]
                equal += sum(splits.get((b, q["block"], i)) == (RADII.size if k is None else k, false) for i, (k, false) in enumerate(part[b]))
    old = {1: {q["run_length"]: q for q in rows(read(source(args.data, "runs"))) if q["pair"] == args.pair}}
    for b in units:
        claims, false = (np.mean([v[i] is not None if i == 0 else v[i] for v in result[b]]) for i in (0, 1))
        recorded = f" (recorded: {100 * old[1][args.run]['false_share']:.1f}% of {old[1][args.run]['splits']:.0f})" if b == 1 else ""
        print(f"{args.pair}, runs of {args.run} images, units of {b:3d}: {100 * claims:5.1f}% of {len(result[b])} splits claim, {100 * false:.1f}% are false{recorded}")
    total = sum(map(len, result.values()))
    if splits:
        print(f"{equal} of {total} calibrations equal the recorded ones")
    return not splits or equal == total


def built(args):
    """Passes over the four built streams, for two forecasts and four sets of weights."""
    old = {(q["stream"], q["forecast"], q["weights"]): q for q in rows(read(args.data / "results/built_streams.csv"))}
    for number, kind in enumerate(("level", "binary", "moving", "slope")):
        for (forecast, name), k in study.false_passes(kind, args.count, [14040, number, 0]).items():
            q = old[kind, forecast, name]
            print(f"{kind:7s} forecast {forecast:g}, weights {name}: {k} of {args.count} passes false (recorded: {q['false_passes']:.0f} of {q['passes']:.0f})")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    options = dict(tables=(), passes=("pair", "p", "delta", "limit", "prefix", "other_weights", "count", "show"), sampling=("pair", "delta", "limit"),
                   stretches=("pair", "order", "limit", "count"), checks=("pair", "count"), runs=("pair", "run", "count"), built=("count",))
    kinds = dict(pair=dict(required=True), p=dict(type=float, default=0.1, help="labelling probability"), delta=dict(type=float, default=0.05),
                 limit=dict(type=float, default=0.25), prefix=dict(type=int, help="expected labels in a shorter prefix: 25, 50, 100 or 200"),
                 other_weights=dict(action="store_true", help="the four weights that are only used for comparison"),
                 order=dict(choices=("stored", "permuted"), default="stored"), run=dict(type=int, choices=(10, 20, 50, 100, 200), default=200),
                 show=dict(action="store_true", help="print every pass"))
    counts = dict(passes=20, stretches=1000, checks=100, runs=200, built=20)
    for name, wanted in options.items():
        c = commands.add_parser(name, help=globals()[name].__doc__.split("\n")[0])
        c.add_argument("data", type=Path)
        for option in wanted:
            c.add_argument("--" + option.replace("_", "-"), **(kinds[option] if option != "count" else dict(type=int, default=counts[name])))
    args = parser.parse_args()
    if globals()[args.command](args) is False:
        sys.exit("the results differ from the recorded ones")


if __name__ == "__main__":
    main()
