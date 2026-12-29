# IMC Prosperity 3: Team Black Box Crew

Algorithmic and manual trading strategies built by Team Black Box Crew for the IMC Prosperity 3 trading competition, covering all five rounds.

**Final result: 162nd place, with 633,745 SeaShells.**

![Final standings screen: BLACK_BOX_CREW finished 162nd with 633.745 shells](IMC-Rank.jpeg)

## How it works

Each round adds new products to a simulated exchange. A submission is one Python file with a `Trader` class: on every tick the exchange calls `Trader.run(state)` with the order books and our positions, and it returns our orders. Most rounds also have a separate manual challenge, a one-off optimisation or game theory puzzle.

| Round | Products added | Algorithm | Manual challenge |
|---|---|---|---|
| 1 | Rainforest Resin, Kelp, Squid Ink | Market making around a fair value | Currency arbitrage |
| 2 | Picnic Baskets, Croissants, Jams, Djembes | Basket arbitrage and component market making | Choosing containers |
| 3 | Volcanic Rock and five vouchers | Volatility smile fitting, delta hedging | Two-bid reserve price auction |
| 4 | Magnificent Macarons | Cross-market pricing with a sunlight signal | Choosing suitcases |
| 5 | None (trader identities revealed) | Tuned Round 4 algorithm | Not included |

## Repository layout

```text
RoundN/
├── trader.py       Algorithm for the round
├── manual.py       Manual challenge solver (Rounds 1-4)
├── analysis.ipynb  Data exploration (Rounds 2-5)
└── datamodel.py    Exchange data types, identical in every round
```

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/OneFriendlyCoder/IMC-Prosperity-3-Trading.git
cd IMC-Prosperity-3-Trading
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Backtest an algorithm with [prosperity3bt](https://github.com/jmerle/imc-prosperity-3-backtester), which includes the market data. The last argument is the round number:

```bash
prosperity3bt Round4/trader.py 4
```

Add `--vis` to open the run in the visualizer, or `--no-out` to skip saving a log.

Run a manual challenge solver:

```bash
python Round1/manual.py
```

The notebooks can be read as they are. To re-run one, put the competition's data in `RoundN/round-N-island-data-bottle/`; that folder is not tracked in git.

## Strategies

### Market making: Resin, Kelp and Squid Ink

These products share a three-step loop:

1. **Take** any quote mispriced by at least `take_width` against fair value.
2. **Clear** inventory at around fair value to free up position limit.
3. **Make** new quotes around fair value, usually one tick better than the competition.

What differs is the fair value:

- **Rainforest Resin:** fixed at 10,000.
- **Kelp:** midpoint of the large quotes (volume of at least 20), adjusted by a fraction of the last return.
- **Squid Ink:** the same large-quote midpoint, adjusted when price strays too far from its moving average. Dropped from Round 3 onwards.

### Picnic Baskets

| Basket | Croissants | Jams | Djembes |
|---|---:|---:|---:|
| `PICNIC_BASKET1` | 6 | 3 | 1 |
| `PICNIC_BASKET2` | 4 | 2 | 0 |

- **Round 2** trades Basket 1 when its premium over its components moves away from a running average, and market-makes each component with an EMA trend filter. Basket 2 is switched off.
- **Rounds 3 to 5** trade the spread between each basket and its synthetic equivalent when the z-score crosses a threshold.

### Volcanic Rock vouchers

Vouchers are treated as call options with strikes from 9,500 to 10,500, priced with Black-Scholes.

- **Round 3** fits a quadratic volatility smile across recent ticks and looks for vouchers priced away from it.
- **Rounds 4 and 5** compare each voucher's implied volatility with its own EMA and trade when the z-score crosses a per-strike threshold. The gamma-adjusted delta is hedged in Volcanic Rock.

### Magnificent Macarons

- **Sunlight index below 50:** buy up to the position limit and hold. Round 5 also adds an explicit exit once sunlight recovers to 55.
- **Otherwise:** take and make around the import and export prices implied by the foreign market after tariffs and transport fees, with an edge that adapts to volatility.

### Manual challenges

| Round | Approach | Answer from the solver |
|---|---|---|
| 1 | Dynamic programming over log exchange rates | SeaShells → Snowballs → Silicon Nuggets → Pizzas → Snowballs → SeaShells, a 1.0887x return |
| 2 | Brute force over pairs, assuming 10% of players open each container | The 73x and 80x containers |
| 3 | Constrained optimisation against simulated rival bids | Bids of 200 and about 289 |
| 4 | Pair search, with crowding estimated from each option's appeal | The 70x and 73x options |

These are the solvers' outputs under their own assumptions, not necessarily the answers we submitted.

## Backtest results

Profit in SeaShells from `prosperity3bt` with default settings, over three sample days per round, for Rounds 1, 2, 4 and 5:

| Round | Day 1 | Day 2 | Day 3 | Total |
|---|---:|---:|---:|---:|
| 1 | 30,438 | 33,302 | 27,470 | **91,210** |
| 2 | 39,209 | 82,251 | 39,052 | **160,512** |
| 4 | 162,522 | 235,875 | 166,092 | **564,489** |
| 5 | 216,049 | 175,451 | 185,639 | **577,139** |

These are local backtests on historical data, not official scores. Order matching is approximate, and parameters may be fitted to these same days.

## Known limitations

- Rounds 4 and 5 calculate Macaron conversions but always submit 0, so they never convert.
- Round 5 does not use the revealed trader identities. The notebook only explores them.
