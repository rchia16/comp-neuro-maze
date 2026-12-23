"""Pure, probability-scale outcomes. Differences in percentage points."""


def contrasts(early, late):
    def stage(v):
        if len(v) != 4 or any(x is None for x in v):
            return None
        a, b, c, d = v
        if not all(0 <= x <= 1 for x in v):
            raise ValueError(v)
        i = c - d - a + b
        assert abs(i - ((b - d) - (a - c))) < 1e-10
        return dict(
            DR0=100 * (a - b),
            DR2=100 * (c - d),
            DF_R=100 * (a - c),
            DF_H=100 * (b - d),
            I=100 * i,
        )

    e, l = stage(early), stage(late)
    if e is None or l is None:
        return dict(available=False, A=None, F=None, J=None)
    return dict(
        available=True,
        early=e,
        late=l,
        A=e["DR0"] - l["DR0"],
        F=e["DF_H"] - l["DF_H"],
        J=l["I"] - e["I"],
        maintained=all(late[i] >= early[i] for i in (0, 1)),
        preserved=late[3] >= early[3],
        extreme=any(x in (0, 1) for x in [*early, *late]),
    )


def shortcut(seven, eight):
    def counts(v):
        n = len(v)
        c = sum(x is not None for x in v)
        m = v.count("new")
        return dict(
            assigned=n,
            committed=c,
            missed=n - c,
            p=m / c if c else None,
            lo=m / n if n else None,
            hi=(m + n - c) / n if n else None,
        )

    a, b = counts(seven), counts(eight)
    return dict(
        seven=a,
        eight=b,
        FS=None if None in (a["p"], b["p"]) else 100 * (a["p"] - b["p"]),
        bounds=(
            [100 * (a["lo"] - b["hi"]), 100 * (a["hi"] - b["lo"])]
            if seven and eight
            else None
        ),
    )


def minimum(rows, criterion):
    return min(
        (cap for cap, p in rows if p is not None and p >= criterion),
        default=None,
    )


def loss(failed, distance, ticks, contacts, mac, pressure, ref):
    return (
        5 * failed
        + distance / 12
        + ticks / 24
        + contacts / 24
        + pressure * mac / (24 * ref)
    )
