"""Terminus2 that shows the model its earlier reasoning, as the training data did.

Step 0 trained on histories in which every assistant turn keeps its reasoning.
The stock harness sends a history without it. This subclass changes one
thing: before each model call, an earlier turn's reasoning is written into
that turn's content as a <think> block, which the chat template reads back.
The stored history, the parsing of responses, and everything else are the
stock Terminus2.
"""

from harbor.agents.terminus_2.terminus_2 import Terminus2

from harness import inline_reasoning


class KeepReasoningTerminus2(Terminus2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        call = self._llm.call

        async def call_with_reasoning(prompt, message_history=(), **options):
            return await call(prompt=prompt, message_history=inline_reasoning(list(message_history)), **options)

        self._llm.call = call_with_reasoning
