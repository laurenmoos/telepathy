# telepathy

0. **Read.** One prompt pass over the plain `TASK_PROMPT`, with no program. At each layer, the 8 directions along which this problem's tokens vary most become noisy candidate read instructions.
1. **Match.** A candidate close to a cached read instruction adds to that instruction's count. Any other candidate enters the cache as new.
2. **Write.** The model writes an `llm_program` from `read(name, pos)` and `write(name, pos, amount)`.
3. **Trace.** The program runs on the prompt pass only. The model sees each line that ran, what it read or wrote, and how the read values moved against the plain states. Steps 2 and 3 repeat `write.rounds` times.
4. **Check.** The attempt runs with no program and with the program, and Lean says passed or failed. After a failed check, the model edits the program, which is traced and checked again, up to `check.retries` times. The best program is retained.
5. **Cache.** Keep the best program if it passed where the plain attempt failed. Keep read instructions that came back or that a kept program used. Discard the rest.
6. Go to the next problem, at step 0.
