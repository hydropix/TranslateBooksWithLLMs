"""Nothing but the whole translation may reach the book.

Covers reasoning leaking through the untagged fallback, answers cut off or
split into several blocks, reasoning tags that belong to the book, and Ollama
errors sent in the middle of an answer.
"""

import json
from types import SimpleNamespace

import httpx
import pytest

from src.config import TRANSLATE_TAG_IN as IN, TRANSLATE_TAG_OUT as OUT
from src.core.llm.base import LLMResponse
from src.core.llm.policy import RetryPolicy
from src.core.llm.providers.ollama import OllamaProvider
from src.core.llm.thinking.behavior import ThinkingBehavior
from src.core.llm.utils.extraction import TranslationExtractor
from src.core.request_core import ChunkStatus, request_chunk

SOURCE = ("The old captain walked slowly along the pier. He looked at the grey sea and "
          "thought of his lost brother. Nobody in the village had seen the boat again.")
PART_1 = "Le vieux capitaine marchait lentement sur la jetée. Il regardait la mer grise."
PART_2 = "Il pensait à son frère disparu. Personne au village n'avait revu le bateau."
FRENCH = f"{PART_1} {PART_2}"
THINK = "<think>The user wants French. Captain is capitaine, pier is jetée.</think>"


class Client:
    model = "m"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    async def generate(self, prompt, **kwargs):
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return LLMResponse(content=answer)

    def extract_translation(self, raw):
        return TranslationExtractor(IN, OUT).extract(raw)


async def _ask(*answers, source=SOURCE, raw_fallback=True, **kwargs):
    client = Client(*answers)
    outcome = await request_chunk(
        client, SimpleNamespace(system="s", user="u"), source_text=source,
        allow_raw_fallback=raw_fallback, **kwargs)
    return outcome, client.calls


# -- reasoning -------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    f"{THINK}\n{FRENCH}",
    f"The user wants French.</think>\n{FRENCH}",
    f"<Reasoning>Captain is capitaine.</Reasoning>Here is the translation:\n{FRENCH}",
])
async def test_reasoning_is_removed_from_an_untagged_answer(raw):
    outcome, _ = await _ask(raw)
    assert outcome.status is ChunkStatus.FALLBACK
    assert outcome.text == FRENCH


@pytest.mark.asyncio
async def test_answer_made_of_reasoning_only_is_asked_again_then_refused():
    outcome, calls = await _ask("<think>The captain walks along the pier, so the sea is grey and")
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.TRUNCATED, None, 2)
    outcome, calls = await _ask(THINK, f"{IN}{FRENCH}{OUT}")
    assert (outcome.text, calls) == (FRENCH, 2)


# -- cut-off answers ---------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    f"Here is the translation:\n{IN}{PART_1}",
    f"{THINK}{IN}{PART_1}",
    f"{IN}{PART_1}{OUT}\n{IN}Il pensait à son",
])
async def test_cut_off_answer_is_asked_again_then_refused(raw):
    outcome, calls = await _ask(raw)
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.TRUNCATED, None, 2)
    outcome, _ = await _ask(raw, f"{IN}{FRENCH}{OUT}")
    assert outcome.text == FRENCH


@pytest.mark.asyncio
async def test_malformed_closing_tag_after_an_introduction_is_accepted():
    outcome, calls = await _ask(f"Here it is:\n{IN}{FRENCH}</TRANATION>")
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.OK, FRENCH, 1)


@pytest.mark.asyncio
async def test_lone_closing_tag_never_reaches_the_text():
    outcome, _ = await _ask(f"{FRENCH}{OUT}")
    assert outcome.text == FRENCH


# -- several blocks -----------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("raw_fallback", [True, False])
async def test_answer_split_in_parts_is_asked_again_then_refused(raw_fallback):
    split = f"{IN}{PART_1}{OUT}\n\n{IN}{PART_2}{OUT}"
    outcome, calls = await _ask(split, raw_fallback=raw_fallback)
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.REFUSED, None, 2)
    outcome, calls = await _ask(split, f"{IN}{FRENCH}{OUT}", raw_fallback=raw_fallback)
    assert (outcome.text, calls) == (FRENCH, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [
    FRENCH.replace("disparu", "perdu").replace("lentement", "doucement"),  # a draft
    FRENCH,                                                             # the same twice
    SOURCE,                                                             # the source repeated
    "your translation here",                                            # the prompt's example
])
async def test_last_block_is_kept_when_it_replaces_the_others(first):
    outcome, calls = await _ask(f"{IN}{first}{OUT}\nCorrected:\n{IN}{FRENCH}{OUT}")
    assert (outcome.text, calls) == (FRENCH, 1)


@pytest.mark.asyncio
async def test_split_answer_is_seen_without_spaces_between_words():
    first, second = "老船长沿着码头慢慢地走着，望着灰色的大海。", "村里再也没有人见过那条船，他想起了失踪的兄弟。"
    outcome, _ = await _ask(f"{IN}{first}{OUT}{IN}{second}{OUT}")
    assert outcome.status is ChunkStatus.REFUSED
    outcome, calls = await _ask(f"{IN}{first}{OUT}{IN}{first.replace('慢慢地', '缓缓地')}{OUT}")
    assert (outcome.status, calls) == (ChunkStatus.OK, 1)


# -- reasoning tags written in the book ----------------------------------------------

BOOK_SOURCE = "The robot wrote <think>I must flee this city</think> and then it answered."
BOOK_FRENCH = "Le robot écrivit <think>je dois fuir cette ville</think> puis il répondit."


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [
    BOOK_SOURCE, BOOK_SOURCE.replace("<", "&lt;").replace(">", "&gt;")])
@pytest.mark.parametrize("prefix", ["", THINK, "<think>quoting <TRANSLATION>x</TRANSLATION></think>"])
async def test_reasoning_tag_of_the_book_is_kept(source, prefix):
    outcome, calls = await _ask(f"{prefix}{IN}{BOOK_FRENCH}{OUT}", source=source)
    assert (outcome.text, calls) == (BOOK_FRENCH, 1)


@pytest.mark.asyncio
async def test_lone_reasoning_tag_of_the_book_is_kept():
    text = "La balise <think> ouvre le raisonnement du modèle."
    outcome, _ = await _ask(f"{IN}{text}{OUT}", source="The <think> tag opens the reasoning.")
    assert outcome.text == text


@pytest.mark.asyncio
async def test_untagged_answer_is_refused_when_reasoning_and_book_look_alike():
    outcome, _ = await _ask(f"{THINK}{BOOK_FRENCH}", source=BOOK_SOURCE)
    assert outcome.status is ChunkStatus.REFUSED


@pytest.mark.asyncio
async def test_reasoning_inside_the_answer_is_still_removed_for_other_books():
    outcome, _ = await _ask(f"{IN}{THINK}{FRENCH}{OUT}")
    assert outcome.text == FRENCH


# -- reasoning formats of other models ------------------------------------------------

WHY = "The user wants French. Captain is capitaine, pier is jetée."
OTHER_REASONING = [
    f"<thought>{WHY}</thought>",
    f"<Thoughts>{WHY}</Thoughts>",
    f"[THINK]{WHY}[/THINK]",
    f"<seed:think>{WHY}</seed:think>",
    f"◁think▷{WHY}◁/think▷",
    f"<|channel>thought\n{WHY}<channel|>",
    f"<|channel|>analysis<|message|>{WHY}<|end|><|start|>assistant<|channel|>final<|message|>",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", OTHER_REASONING)
async def test_other_reasoning_formats_never_reach_the_text(reasoning):
    outcome, _ = await _ask(f"{reasoning}\n{FRENCH}")
    assert (outcome.status, outcome.text) == (ChunkStatus.FALLBACK, FRENCH)
    outcome, calls = await _ask(f"{reasoning}{IN}{FRENCH}{OUT}")
    assert (outcome.text, calls) == (FRENCH, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    f"{WHY}[/THINK]{FRENCH}",
    f"{IN}<thought>{WHY}</thought>{FRENCH}{OUT}",
    f"[THINK]I will answer {IN}Le port{OUT} or so[/THINK]{IN}{FRENCH}{OUT}",
    f"<|channel|>final<|message|>{FRENCH}<|return|>",
])
async def test_other_reasoning_formats_partly_written(raw):
    outcome, calls = await _ask(raw)
    assert (outcome.text, calls) == (FRENCH, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("opening", ["<thought>", "[THINK]", "<|channel>thought\n"])
async def test_other_reasoning_never_closed_is_refused(opening):
    outcome, calls = await _ask(f"{opening}{WHY} {FRENCH}")
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.TRUNCATED, None, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("source, answer", [
    ("<pensée>Je dois fuir la ville.</pensée> Puis il sortit.",
     "<thought>I must flee the city.</thought> Then he went out."),
    ("[THINK]Je dois fuir la ville.[/THINK] Puis il sortit.",
     "[THINK]I must flee the city.[/THINK] Then he went out."),
    ("Je dois fuir la ville ce soir.</pensée> Puis il sortit.",
     "I must flee the city tonight.</thought> Then he went out."),
])
async def test_similar_markup_of_the_book_is_kept(source, answer):
    outcome, calls = await _ask(f"{IN}{answer}{OUT}", source=source)
    assert (outcome.text, calls) == (answer, 1)
    # Without the tags nothing tells it from reasoning: refused, never cut.
    outcome, _ = await _ask(answer, source=source)
    assert (outcome.status, outcome.text) == (ChunkStatus.REFUSED, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    "The sign read [THINK] in large red letters above the old door.",
    "He wrote <thought> on the wall, then left the room without a word.",
    "[Think] said the sign above the old door, in large red letters.",
])
async def test_lone_marker_inside_the_text_is_kept(answer):
    source = "Un panneau disait [RÉFLÉCHIS] en grandes lettres rouges au-dessus de la porte."
    for raw in (f"{IN}{answer}{OUT}", answer):
        outcome, calls = await _ask(raw, source=source)
        assert (outcome.text, calls) == (answer, 1)


# -- a note after the answer ------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("note", [
    f"Note: I kept the {IN} tags as requested.",
    f"Note: the text is between `{IN}` and `{OUT}`.",
    f"(I used the {IN} and {OUT} tags as requested.)",
])
@pytest.mark.parametrize("raw_fallback", [True, False])
async def test_note_quoting_the_tag_does_not_reject_the_answer(note, raw_fallback):
    outcome, calls = await _ask(f"{IN}{FRENCH}{OUT}\n{note}", raw_fallback=raw_fallback)
    assert (outcome.status, outcome.text, calls) == (ChunkStatus.OK, FRENCH, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("rest", [
    f"Then the end: {IN}Il pensait à son",
    f"and then {IN} Il pensait à son",
    f"and then {IN}\nil pensait à son",
    f"and then {IN}{PART_2}{OUT}",
    f"{IN}il pensait à son",
])
async def test_second_part_after_words_is_not_taken_for_a_note(rest):
    outcome, calls = await _ask(f"{IN}{PART_1}{OUT}\n{rest}")
    assert (outcome.ok, calls) == (False, 2)


@pytest.mark.asyncio
async def test_very_different_draft_is_still_refused():
    draft = "Un marin arpentait le quai au crépuscule; son cadet ne reviendrait plus."
    outcome, _ = await _ask(f"{IN}{draft}{OUT}{IN}{FRENCH}{OUT}")
    assert outcome.status is ChunkStatus.REFUSED


# -- Ollama streams --------------------------------------------------------------------

def _line(text, done=False):
    return {"message": {"content": text}, "done": done}


async def _ollama(*streams):
    requests = []

    def handler(request):
        lines = streams[min(len(requests), len(streams) - 1)]
        requests.append(1)
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())

    provider = OllamaProvider(api_endpoint="http://localhost:11434/api/chat", model="m",
                              context_window=2048,
                              retry_policy=RetryPolicy(max_attempts=2, base_delay=0))
    provider._thinking_behavior = ThinkingBehavior.STANDARD
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        return await provider.generate("prompt"), len(requests)
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [
    [_line(PART_1), {"error": "an error was encountered while running the model"}],
    [_line(PART_1)],
])
async def test_ollama_answer_broken_midway_is_retried_never_accepted(broken):
    response, requests = await _ollama(broken)
    assert (response, requests) == (None, 2)
    response, requests = await _ollama(broken, [_line(FRENCH), _line("", done=True)])
    assert (response.content, requests) == (FRENCH, 2)
