# Request policy on the Server Edition

[Results](base.md) · [Correctness](correctness.txt)

The warm-up trace on the measured B build reported the prefill mask after the actual reuse decision, the decode mask on the first decode forward and the restored mask (63) on exit. The timed runs did not enable the trace. All 17 traces matched the expected phase decisions. These are permissions, not execution counts or isolated savings.

A letter selects the **previous path** for that phase where there is an alternative: **P** = prefill, **D** = decode, **PD** = both. A dash means leave both permitted. The columns follow the stacked PR groups; they do not enable or revert whole commits. ABI, weight layout and state ownership remain coherent. The two middle columns always allow their paths. The #3299 choice concerns the launch probe, not whether PDL may run on Blackwell. Parking is not exercised by every request.

| Workload | #3299 | #3300–3304 | #3305–3308 | #3309–3310 | #3311 | #3312–3314 | Masks (prefill / decode) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| 64 cold | P | P | — | — | D | P | 28 / 47 |
| 512 in sequence | P | — | — | — | PD | — | 46 / 47 |
| 64 final | P | P | — | — | — | P | 28 / 63 |
| 512 cold | — | P | — | — | P | — | 45 / 63 |
| 2,048 | PD | — | — | — | D | P | 30 / 46 |
| 4,096 | PD | P | — | — | — | — | 60 / 62 |
| 8,192 | P | P | — | — | — | P | 28 / 63 |
| 16,384 | PD | P | — | — | PD | P | 12 / 46 |
| 32,768 | — | P | — | — | PD | P | 13 / 47 |
| Chat 1 | D | P | — | — | — | P | 29 / 62 |
| Chat 2 | D | — | — | — | P | P | 15 / 62 |
| Chat 3 | PD | — | — | — | D | — | 62 / 46 |
| Chat 4 | D | P | — | — | PD | P | 13 / 46 |
| Chat 5 | PD | P | — | — | PD | P | 12 / 46 |
| Chat 6 | D | P | — | — | — | P | 29 / 62 |
| Chat 7 | — | P | — | — | PD | P | 13 / 47 |
| Chat 8 | P | P | — | — | P | P | 12 / 63 |

Total over 102 cells: **34 P, 7 D, 11 PD, 50 unchanged** (204 phase decisions).

The recorded inputs had zero reused prefix tokens. The selector uses fresh/reused token counts and cold state, not the chat label. It adds no phase overrides to unmatched shapes. Other cards and checkpoints are not opted into the new policy. The final A/B checks the combined selection against dev; there is no all-on vs mixed-policy speed claim here.
