# AgentRAG Evaluation Suite Rules

Follow these rules strictly when building and running the DeepEval LLM evaluation suite for AgentRAG:

1. **100% Free & Open Source:** DeepEval defaults to OpenAI as the judge, so always configure a custom judge via a `DeepEvalBaseLLM` subclass using Ollama or the Groq free tier. Always set `DEEPEVAL_TELEMETRY_OPT_OUT=YES`. Never require `OPENAI_API_KEY`.
2. **Minimal App Changes:** Do not change existing app logic unless a phase explicitly requires it. If a small hook is needed (e.g., to expose retrieved docs or node traces), make the minimal change and explicitly list it.
3. **Location & Code Style:** Put all evaluation code, datasets, results, and documentation under `evals/`. Keep code simple, with comments explaining *why*, not *what*.
4. **Rate-Limit Safety:** Respect API rate limits with retry/backoff logic and include a `--limit N` flag so evaluations can be tested on 5 questions first.
5. **Real Execution & Honest Reporting:** Never invent or estimate numbers. Run evaluations for real, save outputs to `evals/results/`, and report actual observed numbers. If something fails, report it honestly.
6. **Phase-End Workflow:** At the end of every phase:
   - Add a section to `evals/EXPLAINER.md` covering what was built, why each metric/choice was made, how to run it, what the results mean, and its limitations.
   - Summarize the phase in chat in simple language.
   - **STOP** and wait for user approval before starting the next phase.

