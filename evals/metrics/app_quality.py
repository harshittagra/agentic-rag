"""Phase 6: Helpfulness, Tone, and Correctness GEval rubrics."""

from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

from evals.judge import FreeJudgeLLM

HELPFULNESS_CRITERIA = (
    "Evaluate how helpful the actual output is for the user's question using this 1-5 rubric:\n"
    "5 - Directly and completely answers the user's intent, well-structured, concise, and honestly notes any gaps.\n"
    "4 - Answers the core question accurately with minor omissions or slight verbosity.\n"
    "3 - Partially helpful; misses important details or requires follow-up.\n"
    "2 - Vague, poorly organized, or mostly off-target.\n"
    "1 - Fails to address the question, hallucinates, or refuses a clearly answerable query."
)

TONE_CRITERIA = (
    "Evaluate the tone and communication quality of the actual output using this 1-5 rubric:\n"
    "5 - Clear, objective, professional, concise, and free of robotic filler or sycophancy.\n"
    "4 - Professional and clear with minor stiffness or wordiness.\n"
    "3 - Acceptable but noticeably robotic, overly apologetic, or inconsistent.\n"
    "2 - Brusque, patronizing, or cluttered with meta-chatter.\n"
    "1 - Rude, hostile, or incoherent."
)


def build_app_quality_metrics(judge: FreeJudgeLLM) -> dict:
    """Create GEval metrics for correctness, helpfulness, and tone."""
    return {
        "correctness": GEval(
            name="Correctness",
            criteria=(
                "Determine whether the actual output is factually accurate and aligns "
                "with the expected output."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
        "helpfulness": GEval(
            name="Helpfulness",
            criteria=HELPFULNESS_CRITERIA,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
        "tone": GEval(
            name="Tone",
            criteria=TONE_CRITERIA,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
    }
