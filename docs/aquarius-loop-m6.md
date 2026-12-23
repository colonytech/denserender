# aquarius-loop on apple m6

render landscape frame zero from the bundled [aquarius-loop scene](../scenes/aquarius-loop/), then verify its state rewind. this run used denserender 0.1.0 on apple m6 with the metal backend and the scene from revision `bcc1a3ba165bd4acfd590ea962cbf07409476cfe`.

```sh
denserender --backend metal frames --state scenes/aquarius-loop --frames 0 --size 7680x4320 --out out/aquarius-loop-m6
denserender --backend metal gates --state scenes/aquarius-loop
```

metal drew the 7680 × 4320 landscape frame in 39.073 ms of gpu time and 42.812 ms of wall time. this was one render of frame zero, with 133,941 trails and 1,473,351 points. the pixel digest was `a04fd6fd28867805fa56970ac4f378b8297f05f68d68ff6424b2d64eee766ac1`.

the separate state check covered 267,882 integer state words. it ran 1,800 steps forward and 1,800 steps backward with zero residual. the apple m1 legacy run and the apple m6 drsp1 run each have their own records. [m1 legacy scene](../receipts/DENSERENDER-E2E-RECEIPT.json) · [m6 drsp1 scene](../receipts/drsp1-apple-m6-receipt.json).
