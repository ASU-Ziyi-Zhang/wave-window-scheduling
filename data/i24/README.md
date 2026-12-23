# I-24 MOTION heads

`sample_heads.csv` holds six head vehicles recorded on I-24 near Nashville, Tennessee, on 22 November 2022 (columns
`head`, `t` in s, `speed` in m/s, 10 Hz). They are examples, one slowdown and one speed-up at each of three speed levels:
`stop` (down to a standstill), `low` and `mid`. The names are ours; vehicle identifiers and clock times are left out.

To extract more heads from the released data (one day of the INCEPTION release, JSON):

```bash
python data/i24/i24_extract.py <day.json> records.npz -1 <start, Unix time> <end, Unix time>    # -1: westbound
python data/i24/select_heads.py records.npz heads.csv
```

`select_heads.py` holds the rule: a record lasts at least 40 s and has a change of speed of at least 3 m/s, with a higher
speed of at least 20 mph, that starts 15 s or later after the start of the record and ends 12 s or more before its end.

## Terms

The data come from I-24 MOTION under its data use agreement (<https://github.com/I24-MOTION/I24M_documentation>), and the
sample keeps the same terms, not the license of the code: free use, no attempt to re-identify individuals or to cause
them harm, data provided as is, and published work cites

> Gloudemans, D., Wang, Y., Ji, J., Zachar, G., Barbour, W., Hall, E., Cebelak, M., Smith, L. and Work, D.B., 2023.
> I-24 MOTION: An instrument for freeway traffic science. Transportation Research Part C 155, 104311.
