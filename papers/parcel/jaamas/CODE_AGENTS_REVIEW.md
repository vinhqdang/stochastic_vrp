# Literature check: agents that write code and can run tests (22 December 2026)

Goal: find an open place for an algorithm where success is observable. Reading depth: **[A]** abstract, **[P]** parts of
the paper, **[S]** search summary only. Not finding a paper is not proof that none exists.

## Taken

| Idea | Who has it | Read |
|---|---|---|
| Refine one program or draw a new one, as a bandit | REx (NeurIPS 2024) 2405.17503 | S |
| Learned choice of the next repair to expand | CodeTriage 2610.15894 | A |
| Tree search under a small evaluation budget; cost-calibrated search | ExTS 2608.23848; CostAda 2607.26828 | A |
| Tree search for software agents | SWE-Search (ICLR 2025) 2410.20285 | S |
| Continue or restart a run (restarts lose to continuing at 75k tokens) | 2610.35971; 2608.03222 | A; S |
| Number of samples under imperfect tests | SPLIT 2610.23255; 2411.17501 | A; S |
| Budget split over pipeline phases, fixed before execution | ZEBRA 2605.20485 | P |
| Blame for a failed run by replay | Causal Agent Replay 2606.08275 | S |
| Context cost under prefix caching | 2611.22238 | S |
| k versions of each of n functions, test the combinations | Parsel 2212.10561; DecompRL 2607.02390 | P |
| Grouping whole patches by the tests they pass, then crossover | EvolRepair 2604.02134 | S |

## Apparently open

Parsel and DecompRL draw **the same number k** of versions of every module. ZEBRA sets its split once, before any result;
its authors name online reallocation as an extension and report that one variant did not help. No paper was found that
uses the **results of the recombined programs** to decide **which module to sample next**.

Setting: n agents write one module each, only the assembled program can be tested, model tokens are expensive and test
runs are cheap. Running all combinations gives a table of test results indexed by module versions. That table carries
evidence on which module still lacks a correct version. The algorithm keeps a posterior over
"module i already has a correct version", and buys the next version where the gain in the probability of a complete
correct program per token is largest.

Theory targets: an index rule and its optimality when module states are known; the loss when they are inferred from the
table; when the table identifies the missing module and when it cannot.

## Upper limit on the saving (simulation, independent modules, no format cost)

Tokens of uniform k divided by tokens of an allocator that knows which modules are done:

| Modules | all p = 0.5 | all p = 0.2 | one hard (0.1), rest 0.7 |
|---|---|---|---|
| 3 | 1.57 | 1.75 | 2.36 |
| 5 | 1.90 | 2.15 | 3.25 |
| 8 | 2.20 | 2.54 | 4.12 |

This is a ceiling. The real gain depends on how much the table reveals.

## Risks

1. If each module has its own reliable tests, the problem is trivial: resample a module until its tests pass (Parsel's
   sequential case). The setting needs modules without such tests, and model-written module tests are a required baseline.
2. The table may say little: a program often fails every test until all modules are right.
3. DecompRL reports that untrained models lose accuracy when forced into modules ("format tax"). Writing the whole
   program repeatedly at equal tokens is a required baseline, and may win.
4. Errors may sit in the plan or the interfaces, which resampling a module cannot fix; 2510.10460 [A] attributes 75.3% of
   failures to the gap between planner and coder.

## Gate before any algorithm is built

Use tasks with several methods or functions and a hidden end-to-end test. Draw many versions of each module once, then
replay every policy offline on the same pool, so that policies cost no further model calls.

- Stop if module versions rarely differ in correctness, or if whole-program sampling beats modular sampling at equal tokens.
- Stop if an allocator with perfect knowledge saves less than 30% of tokens against uniform k.
- Continue only if the inferred posterior recovers at least half of that saving and beats REx-style repair.

## Outcome of the small batch (22 December 2026): gate failed

ClassEval (Hugging Face), 30 classes with at least 4 methods drawn at random, 29 usable, 141 methods; a method is a module.
Ten versions of each method and ten whole classes per model, temperature 0.8, 3,540 calls, USD 0.43. A method version counts as correct if the
reference class with that method replaced passes all tests. Generation and grading scripts were scratch code and are not kept.

| | Llama 3.1 8B | Gemma 4 31B |
|---|---|---|
| methods never / sometimes / always correct in 10 draws | 24 / 98 / 19 | 21 / 18 / 102 |
| whole class passes, one draw | 24.8% | 61.0% |
| saving of perfect knowledge against uniform k (dollars) | 46% | 14% |

Classes solved (%) at equal dollars, budget in units of one whole-class draw:

| Budget | 8B: uniform | 8B: perfect knowledge | 8B: whole | 31B: uniform | 31B: perfect knowledge | 31B: whole |
|---|---|---|---|---|---|---|
| 2 | 12 | 22 | 31 | 50 | 51 | 63 |
| 4 | 27 | 41 | 37 | 55 | 58 | 65 |
| 8 | 41 | 52 | 40 | 60 | 62 | 68 |

- Gemma fails both stop rules: the ceiling is under 30%, and repeated whole-class sampling wins at every budget even
  against an allocator with perfect knowledge. Its methods are almost all always right or never right, so choosing
  which one to resample has little value.
- With the 8B model the ceiling is 46%, and perfect knowledge beats whole-class sampling from 4 draws on. An
  allocator that must infer the state would get less. Every module call pays again for the class specification.
- On output tokens alone (specification free), the 8B model solves 43 / 51 / 37 (uniform / perfect / whole) at budget 4, and
  Gemma 61 / 62 / 66.

Limits: 29 small classes, no intervals, one benchmark. Correctness is judged next to reference methods, so a version that is only
consistent with other generated versions counts as wrong, which works against modular sampling. Programs too large to write in one call
were not tested.
